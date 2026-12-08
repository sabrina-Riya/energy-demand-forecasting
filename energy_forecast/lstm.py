"""LSTM forecaster (Keras / TensorFlow).

Architecture
------------
    sequence input  (last ``window`` hours: scaled demand + calendar signals)
        -> LSTM -> Dropout ----------------------\
                                                   concat -> Dense(64) -> Dense(1)
    target-time calendar (hour, weekday, ... of T) -> Dense(16) ---/

The second input lets the network know *which hour/day it is forecasting*,
information the tree models also receive. It is known in advance, so it is not
leakage.

Leakage controls
----------------
* demand is standardised with the mean/std of the TRAINING period only;
* windows end at ``T - horizon`` so the network never sees demand at/after the
  forecast origin;
* samples are assigned to train/val/test by their target timestamp.

Training is epoch-by-epoch with on-disk checkpoints, so an interrupted run can
be resumed (handy on laptops and free Colab sessions).
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from keras import layers  # noqa: E402

from .features import calendar_features  # noqa: E402

SEQ_CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_holiday"]
TARGET_CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos", "is_weekend", "is_holiday"]


@dataclass
class SequenceData:
    seq: np.ndarray  # (N, channels): scaled demand + calendar signals for every hour
    cal: np.ndarray  # (N, k): calendar descriptors of every hour (used for the target time)
    y: np.ndarray  # (N,) scaled demand
    mean: float
    std: float
    index: pd.DatetimeIndex


def prepare_sequence_data(demand: pd.Series, train_end: str) -> SequenceData:
    """Scale with TRAIN-only statistics and stack the per-hour input channels."""
    train_part = demand.loc[:train_end]
    mean, std = float(train_part.mean()), float(train_part.std())
    scaled = ((demand - mean) / std).to_numpy(dtype=np.float32)
    cal = calendar_features(demand.index)
    seq = np.column_stack([scaled, cal[SEQ_CAL].to_numpy(dtype=np.float32)]).astype(np.float32)
    return SequenceData(
        seq=seq,
        cal=cal[TARGET_CAL].to_numpy(dtype=np.float32),
        y=scaled,
        mean=mean,
        std=std,
        index=demand.index,
    )


class WindowDataset(keras.utils.PyDataset):
    """Builds (window, target) batches on the fly: memory-friendly for 145k samples."""

    def __init__(self, data: SequenceData, positions, horizon: int, window: int,
                 batch_size: int = 256, shuffle: bool = False, seed: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.data = data
        self.positions = np.asarray(positions)
        self.horizon, self.window, self.batch_size = horizon, window, batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.order = self.positions.copy()
        if shuffle:
            self.rng.shuffle(self.order)
        assert self.positions.min() - horizon - window + 1 >= 0, "window reaches before start of data"

    def __len__(self) -> int:
        return math.ceil(len(self.order) / self.batch_size)

    def __getitem__(self, i: int):
        pos = self.order[i * self.batch_size:(i + 1) * self.batch_size]
        last_seen = pos - self.horizon  # forecast origin (inclusive)
        idx = last_seen[:, None] - np.arange(self.window - 1, -1, -1)[None, :]
        x = {"sequence": self.data.seq[idx], "target_calendar": self.data.cal[pos]}
        return x, self.data.y[pos]

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self.rng.shuffle(self.order)


def make_datasets(data: SequenceData, target_index: pd.DatetimeIndex, masks, horizon, window,
                  batch_size, seed):
    """Create train/val/test datasets from boolean masks over ``target_index``."""
    pos_all = data.index.get_indexer(target_index)
    assert (pos_all >= 0).all()
    m_train, m_val, m_test = masks
    return (
        WindowDataset(data, pos_all[m_train], horizon, window, batch_size, shuffle=True, seed=seed),
        WindowDataset(data, pos_all[m_val], horizon, window, batch_size),
        WindowDataset(data, pos_all[m_test], horizon, window, batch_size),
    )


def build_lstm_model(window: int, units: int = 64, dropout: float = 0.1, lr: float = 1e-3) -> keras.Model:
    seq_in = keras.Input((window, 1 + len(SEQ_CAL)), name="sequence")
    cal_in = keras.Input((len(TARGET_CAL),), name="target_calendar")
    x = layers.LSTM(units)(seq_in)
    x = layers.Dropout(dropout)(x)
    c = layers.Dense(16, activation="relu")(cal_in)
    z = layers.Concatenate()([x, c])
    z = layers.Dense(64, activation="relu")(z)
    out = layers.Dense(1)(z)
    model = keras.Model({"sequence": seq_in, "target_calendar": cal_in}, out, name="lstm_forecaster")
    model.compile(optimizer=keras.optimizers.Adam(lr, clipnorm=1.0), loss="mse", metrics=["mae"])
    return model


@dataclass
class TrainOutcome:
    model: keras.Model
    finished: bool
    history: list
    best_epoch: int


def _get_lr(model) -> float:
    return float(keras.ops.convert_to_numpy(model.optimizer.learning_rate))


def train_lstm(build_fn, train_ds, val_ds, ckpt_dir: Path, max_epochs: int = 30, patience: int = 5,
               lr_patience: int = 2, max_seconds: float | None = None, resume: bool = True) -> TrainOutcome:
    """Epoch-by-epoch training with early stopping, LR decay and resumable checkpoints.

    ``max_seconds`` stops *starting* new epochs after the budget is used up; run the same
    command again to continue where it stopped (``finished`` is False in that case).
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path, state_path = ckpt_dir / "last.keras", ckpt_dir / "best.weights.h5", ckpt_dir / "state.json"

    state = {"epochs_done": 0, "best_val": float("inf"), "best_epoch": 0, "wait": 0, "lr_wait": 0,
             "history": [], "finished": False}
    if resume and state_path.exists() and last_path.exists():
        state = json.loads(state_path.read_text())
        model = keras.models.load_model(last_path)
        print(f"Resuming LSTM training from epoch {state['epochs_done']}"
              f"{' (already finished)' if state['finished'] else ''}")
    else:
        model = build_fn()

    started = time.time()
    while not state["finished"] and state["epochs_done"] < max_epochs:
        if max_seconds is not None and state["epochs_done"] > 0 and time.time() - started > max_seconds:
            break
        t0 = time.time()
        epoch = state["epochs_done"] + 1
        h = model.fit(train_ds, validation_data=val_ds, epochs=1, verbose=0).history
        row = {"epoch": epoch, "loss": h["loss"][-1], "val_loss": h["val_loss"][-1],
               "val_mae_scaled": h["val_mae"][-1], "lr": _get_lr(model)}
        state["history"].append(row)
        state["epochs_done"] = epoch

        if row["val_loss"] < state["best_val"] - 1e-5:
            state.update(best_val=row["val_loss"], best_epoch=epoch, wait=0, lr_wait=0)
            model.save_weights(best_path)
        else:
            state["wait"] += 1
            state["lr_wait"] += 1
            if state["lr_wait"] >= lr_patience:
                model.optimizer.learning_rate.assign(max(row["lr"] * 0.5, 1e-5))
                state["lr_wait"] = 0
        if state["wait"] >= patience or epoch >= max_epochs:
            state["finished"] = True

        model.save(last_path)
        state_path.write_text(json.dumps(state, indent=2))
        print(f"epoch {epoch:>2}/{max_epochs}  loss={row['loss']:.4f}  val_loss={row['val_loss']:.4f}  "
              f"lr={row['lr']:.1e}  best_epoch={state['best_epoch']}  ({time.time() - t0:.0f}s)", flush=True)

    if state["finished"] and best_path.exists():
        model.load_weights(best_path)  # restore the best epoch (lowest validation loss)
    return TrainOutcome(model, state["finished"], state["history"], state["best_epoch"])


def predict_mw(model: keras.Model, ds: WindowDataset, data: SequenceData) -> pd.Series:
    """Predict and convert back to MW. Output order follows ``ds.positions`` (unshuffled)."""
    scaled = model.predict(ds, verbose=0).ravel()
    return pd.Series(scaled * data.std + data.mean, index=data.index[ds.positions], name="lstm")

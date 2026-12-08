"""Stores model predictions on disk so stages can be run (and re-run) independently."""
from __future__ import annotations

import json

import pandas as pd

from .config import Config


class ResultsStore:
    """``predictions_val.csv`` / ``predictions_test.csv``: one column per model + ``actual``.

    If the experiment settings change (horizon, split dates, LSTM window) the old
    predictions would be inconsistent, so they are discarded automatically.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dir = cfg.results_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.paths = {"val": self.dir / "predictions_val.csv", "test": self.dir / "predictions_test.csv"}
        self.meta_path = self.dir / "run_config.json"
        self._reset_if_stale()

    def _reset_if_stale(self) -> None:
        sig = self.cfg.signature()
        if self.meta_path.exists() and json.loads(self.meta_path.read_text()) != sig:
            print("Experiment settings changed -> discarding previously stored predictions.")
            for p in self.paths.values():
                p.unlink(missing_ok=True)
        self.meta_path.write_text(json.dumps(sig, indent=2))

    def update(self, key: str, val_pred: pd.Series, test_pred: pd.Series,
               y_val: pd.Series, y_test: pd.Series) -> None:
        for split, pred, y in (("val", val_pred, y_val), ("test", test_pred, y_test)):
            path = self.paths[split]
            if path.exists():
                df = pd.read_csv(path, index_col=0, parse_dates=True)
            else:
                df = pd.DataFrame({"actual": y.to_numpy()}, index=y.index)
                df.index.name = "timestamp"
            if not df.index.equals(pred.index):
                raise ValueError(f"Prediction index for '{key}' does not match the stored {split} index.")
            df[key] = pred.to_numpy()
            df.to_csv(path)

    def load(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        if not self.paths["test"].exists():
            raise FileNotFoundError("No predictions found. Run `python -m energy_forecast.train` first.")
        read = lambda p: pd.read_csv(p, index_col=0, parse_dates=True)  # noqa: E731
        return read(self.paths["val"]), read(self.paths["test"])

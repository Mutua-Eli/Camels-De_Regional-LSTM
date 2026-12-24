"""Run both notebooks end to end on synthetic data, with training cut to a few batches.

The stored notebooks are not modified: executed copies go to a temporary folder.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import nbformat
from make_synthetic_data import main as make_data
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
# Settings shortened for the test, as (original text, replacement).
QUICK = {
    "01_regional_lstm_training.ipynb": [
        ("EPOCHS           = 50 ", "EPOCHS           = 1 "),
        ("STEPS_PER_EPOCH  = 1000", "STEPS_PER_EPOCH  = 2"),
        ("VALIDATION_STEPS = 100", "VALIDATION_STEPS = 1"),
        ("RETRAIN_MODELS = False\n\n", "RETRAIN_MODELS = True\n\n"),
        ("dpi=600", "dpi=60"),
    ],
    "02_ungauged_prediction.ipynb": [("dpi=600", "dpi=60")],
}


def run(name: str, workdir: Path) -> None:
    notebook = nbformat.read(ROOT / "notebooks" / name, as_version=4)
    code = [c for c in notebook.cells if c.cell_type == "code"]
    for old, new in QUICK[name]:
        hits = [c for c in code if old in c.source]
        if not hits:
            raise RuntimeError(f"{name}: setting not found: {old!r}")
        for cell in hits:
            cell.source = cell.source.replace(old, new)
    NotebookClient(notebook, timeout=600, resources={"metadata": {"path": str(workdir)}}).execute()
    print(f"OK {name}: {len(code)} code cells")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["CAMELS_LSTM_DATA"] = tmp
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        make_data(Path(tmp))
        for name in QUICK:  # the second notebook uses the model trained by the first
            run(name, Path(tmp))
        results = {p.name for p in (Path(tmp) / "results").iterdir()}
        expected = {"NSE_best_model.xlsx", "NSE_comparison_boxplot.png", "LSTM128_P_T.keras",
                    "Ungauged_Streamflows_Predictions.xlsx"}  # fmt: skip
        if missing := expected - results:
            print("missing outputs:", sorted(missing))
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

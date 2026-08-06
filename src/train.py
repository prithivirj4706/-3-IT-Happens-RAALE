"""
CLI entry point: `python -m src.train --data <csv> --out <dir>`.

Runs the same pure `run_training()` used by the live API's job runner, but
writes straight to a directory instead of the DB-backed model store — this
is what `make verify-repro` (docs/02-trd.md §5.4) calls twice and diffs.
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.features.bundle import save_bundle
from src.modeling.train import run_training


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    result = run_training(df, seed=args.seed, progress_cb=lambda p, f, phase: print(f"  [{phase}] {p} ok, {f} failed"))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(result.model_blob, out_dir / "model.joblib")
    save_bundle(str(out_dir / "encoders.joblib"), **result.encoder_bundle_kwargs)
    (out_dir / "metrics.json").write_text(json.dumps(result.metrics, indent=2))

    print(f"rows_received={result.rows_received} rows_processed={result.rows_processed} "
          f"rows_failed={result.rows_failed}")
    print(f"promoted={result.promoted} reason={result.reason_not_promoted}")
    print(f"test roc_auc={result.metrics['test_metrics']['roc_auc']:.4f} "
          f"pr_auc={result.metrics['test_metrics']['pr_auc']:.4f}")
    print(f"wrote artifacts to {out_dir}")


if __name__ == "__main__":
    main()

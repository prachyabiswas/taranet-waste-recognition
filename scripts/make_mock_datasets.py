"""Generate procedural mock datasets with the real Kaggle folder layouts (pipeline testing only)."""

import argparse

from taranet.mock import make_mock_datasets

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="mock_data")
    ap.add_argument("--per-class", type=int, default=24)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root = make_mock_datasets(args.out, per_class=args.per_class, size=args.size, seed=args.seed)
    print(f"mock datasets written to {root}")

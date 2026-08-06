"""
Reproducibility diff — docs/02-trd.md §5.4. Exits non-zero on any numeric
divergence beyond tolerance (excluding trained_at, which is a timestamp and
expected to differ) and prints every diverging key.
"""
import argparse
import json
import math
import sys

IGNORE_KEYS = {"trained_at"}


def deep_diff(a, b, path, tol, out):
    if isinstance(a, dict):
        for k in a:
            if k in IGNORE_KEYS and path == "":
                continue
            if k not in b:
                out.append(f"{path}.{k}: key missing in second file")
                continue
            deep_diff(a[k], b[k], f"{path}.{k}", tol, out)
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append(f"{path}: list length differs ({len(a)} vs {len(b)})")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            deep_diff(x, y, f"{path}[{i}]", tol, out)
    elif isinstance(a, float):
        if not math.isclose(a, b, abs_tol=tol, rel_tol=0):
            out.append(f"{path}: {a} != {b} (diff={abs(a - b):.2e})")
    else:
        if a != b:
            out.append(f"{path}: {a!r} != {b!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file_a")
    parser.add_argument("file_b")
    parser.add_argument("--tol", type=float, default=1e-9)
    args = parser.parse_args()

    a = json.loads(open(args.file_a).read())
    b = json.loads(open(args.file_b).read())

    diffs = []
    deep_diff(a, b, "", args.tol, diffs)

    if diffs:
        print(f"REPRODUCIBILITY FAILURE — {len(diffs)} diverging key(s):")
        for d in diffs:
            print(f"  {d}")
        sys.exit(1)

    print(f"OK — {args.file_a} and {args.file_b} match within tol={args.tol}")
    sys.exit(0)


if __name__ == "__main__":
    main()

import argparse
import csv
import math

def read_log(path):
    """Read the training log CSV and return a list of rows (one dict per step)."""
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            # float() already understands "nan" and "inf", so bad values
            # come through as real floats instead of crashing here!
            # And also the NaN check can then deal with them later.
            rows.append({
                "step": int(raw["step"]),
                "loss": float(raw["loss"]),
                "grad_norm": float(raw["grad_norm"]),
            })
    return rows

def find_non_finite(rows):
    """For each column, find the first step where it became nan or inf."""
    problems = []
    for column in ("loss", "grad_norm"):
        for row in rows:
            value = row[column]
            # Can't use value == float("nan") here because nan never equals
            # anything, not even itself. isfinite() catches nan AND inf.
            if not math.isfinite(value):
                problems.append((row["step"], column, value))
                break  # once a column breaks, every later row is usually broken too
    # Sort by step so the report reads in the order things went wrong
    problems.sort()
    return problems

def main():
    parser = argparse.ArgumentParser(description="Check an AI training log for common failures.")
    parser.add_argument("csv_file", help="path to a CSV with step, loss, grad_norm columns")
    args = parser.parse_args()

    rows = read_log(args.csv_file)

    bad_values = find_non_finite(rows)
    if bad_values:
        for step, column, value in bad_values:
            print(f"[NaN/inf] {column} first became {value} at step {step}")
    else:
        print("No NaN/inf values found.")


if __name__ == "__main__":
    main()
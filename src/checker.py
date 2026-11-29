import argparse
import csv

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


def main():
    parser = argparse.ArgumentParser(description="Check an AI training log for common failures.")
    parser.add_argument("csv_file", help="path to a CSV with step, loss, grad_norm columns")
    args = parser.parse_args()

    rows = read_log(args.csv_file)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
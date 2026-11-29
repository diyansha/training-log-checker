import argparse
import csv
import math
import sys

# 2%, not 1%: with 1% the small up-and-down noise on a plateau kept
# counting as "improvement" and the stall in stalled_loss.csv was missed.
STALL_MIN_IMPROVEMENT = 0.02
REQUIRED_COLUMNS = ("step", "loss", "grad_norm")

def read_log(path):
    """Read the training log CSV and return a list of rows (one dict per step).

    Raises ValueError if the file is empty or missing a column.
    Rows that aren't numbers get skipped with a warning.
    """
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("file is empty")
        missing = [col for col in REQUIRED_COLUMNS if col not in reader.fieldnames]
        if missing:
            raise ValueError(f"missing column(s): {', '.join(missing)}")

        for raw in reader:
            # float() already understands "nan" and "inf", so bad values
            # come through as real floats instead of crashing here!
            # And also the NaN check can then deal with them later.
            try:
                rows.append({
                    "step": int(raw["step"]),
                    "loss": float(raw["loss"]),
                    "grad_norm": float(raw["grad_norm"]),
                })
            except (ValueError, TypeError):
                # crashed runs often leave a half-written last line, so skip the
                # row instead of killing the whole report.
                # TypeError = row is too short and a cell comes back as None
                print(f"warning: skipped line {reader.line_num}, couldn't read it as numbers: {raw}",
                      file=sys.stderr)

    if not rows:
        raise ValueError("no usable data rows")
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

def find_stall(rows, window=10):
    """Return (since_step, rows_without_improvement) if loss stalled, else None."""
    # Skip nan/inf rows. Any comparison with nan is False, so they'd count as
    # "no improvement" and fake a stall. The NaN check already reports them.
    losses = [(row["step"], row["loss"]) for row in rows if math.isfinite(row["loss"])]
    if not losses:
        return None

    best_step, best_loss = losses[0]
    rows_since_best = 0
    for step, loss in losses[1:]:
        if loss < best_loss * (1 - STALL_MIN_IMPROVEMENT):
            best_step, best_loss = step, loss
            rows_since_best = 0
        else:
            rows_since_best += 1

    if rows_since_best >= window:
        return best_step, rows_since_best
    return None

def find_spikes(rows, factor=5, window=10):
    """Return (step, grad_norm, recent_avg) for every gradient spike."""
    # skip inf/nan here too, one inf in the window would make the average inf
    # and then nothing after it could ever count as a spike
    grads = [(row["step"], row["grad_norm"]) for row in rows if math.isfinite(row["grad_norm"])]

    spikes = []
    # start at `window` so every row has a full window behind it to compare to.
    # means the first 10 rows never get checked, fine for now
    for i in range(window, len(grads)):
        step, grad = grads[i]
        recent = [g for _, g in grads[i - window:i]]
        avg = sum(recent) / window
        if grad > factor * avg:
            spikes.append((step, grad, avg))
    return spikes

def collect_findings(rows, stall_window, spike_factor):
    """Run all three checks and turn whatever they find into report lines."""
    findings = []

    for step, column, value in find_non_finite(rows):
        findings.append(f"[NaN/inf] {column} first became {value} at step {step}")

    stall = find_stall(rows, window=stall_window)
    if stall:
        since_step, count = stall
        findings.append(f"[stall] loss hasn't improved by {STALL_MIN_IMPROVEMENT:.0%} "
                        f"since step {since_step} ({count} logged steps)")

    for step, grad, avg in find_spikes(rows, factor=spike_factor):
        findings.append(f"[spike] grad_norm hit {grad} at step {step} "
                        f"({grad / avg:.1f}x the recent avg of {avg:.2f})")

    return findings


def print_report(path, rows, findings):
    print(f"Training log report: {path} ({len(rows)} rows, steps {rows[0]['step']}-{rows[-1]['step']})")
    if not findings:
        print("  No problems found.")
        return
    for line in findings:
        print("  " + line)
    word = "problem" if len(findings) == 1 else "problems"
    print(f"{len(findings)} {word} found.")

def main():
    parser = argparse.ArgumentParser(description="Check an AI training log for common failures.")
    parser.add_argument("csv_file", help="path to a CSV with step, loss, grad_norm columns")
    parser.add_argument("--stall-window", type=int, default=10,
                        help="logged steps with no real improvement before it counts as a stall (default: 10)")
    parser.add_argument("--spike-factor", type=float, default=5,
                        help="flag grad_norm above this many times the recent average (default: 5)")
    args = parser.parse_args()

    # 0 or negative would flag everything (or nothing), so just refuse those
    if args.stall_window < 1:
        parser.error("--stall-window has to be at least 1")
    if args.spike_factor <= 1:
        parser.error("--spike-factor has to be bigger than 1")

    try:
        rows = read_log(args.csv_file)
    except FileNotFoundError:
        print(f"error: can't find {args.csv_file}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"error: {args.csv_file}: {e}", file=sys.stderr)
        sys.exit(1)

    findings = collect_findings(rows, args.stall_window, args.spike_factor)
    print_report(args.csv_file, rows, findings)


if __name__ == "__main__":
    main()
# Training Log Checker

A command-line tool that reads an AI training log and flags early warning signs that a training run is going wrong.

## The Problem

When training an AI model, things can go wrong without any obvious signs at first. Loss might stop improving, gradients could suddenly explode, or values can turn into NaN, and you might not notice until hours or even days of compute have already been wasted.

I ran into this myself while researching failure modes in multi-agent reinforcement learning (see the [research paper on arXiv](https://arxiv.org/abs/2604.04983)), and it ended up costing me weeks of debugging. Also, most of those failures were silent, so nothing actually crashed and the run just kept going. I wanted something that could catch these issues earlier. This tool reads a training log and points out possible problems and roughly when they started, so you can catch them in minutes instead of weeks.

## How It Works

![System Diagram](docs/system-diagram.png)

You give it a CSV with `step`, `loss`, and `grad_norm` columns. It reads the file, runs three checks, and prints one summary report.

- **NaN/inf check:** finds the first step where `loss` or `grad_norm` became `nan` or `inf`. It reports each column separately, so you can see which one broke first (usually the gradient blows up a step or two before the loss does).
- **Stalled loss:** keeps track of the best loss so far. If loss hasn't beaten it by at least 2% for 10 logged steps in a row, it gets flagged, along with the step where progress stopped. (2% because with 1% the normal noise on a plateau kept counting as "improvement.")
- **Exploding gradients:** flags any step where `grad_norm` is more than 5x the average of the 10 steps before it. Also, unlike the NaN check, it reports every spike and not just the first, since training can recover from a spike and then spike again. (The 5x factor is just a default, see "Changing the thresholds" below.)

If the file is missing, empty, or missing a column, it prints an error and exits. Also, if a single row has a non-number in it (like a half-written last line from a crashed run), it skips that row with a warning and checks the rest.

## Tech Stack

- **Language:** Python 3 (tested on 3.12)
- **Libraries:** `csv`, `math`, `argparse`, `sys`, all built into Python, so there's nothing to install
- **Data storage:** None. The tool just reads an existing CSV log and prints the results in the terminal.
- **Data sources:** CSV logs exported from training runs, plus sample logs in `tests/`
- **Version control:** Git/GitHub

## Setup and Usage

You only need Python 3 and git.

1. Clone the repo and go into it:
   ```bash
   git clone https://github.com/diyansha/training-log-checker.git
   cd training-log-checker
   ```
2. Check that Python 3 is installed (any 3.8+ should work):
   ```bash
   python3 --version
   ```
3. Run it on one of the sample logs:
   ```bash
   python3 src/checker.py tests/nan_loss.csv
   ```
   (On Windows, use `python` instead of `python3`.)

### Example

Input (`tests/nan_loss.csv`, a few rows around where it breaks):
```text
step,loss,grad_norm
160,0.9872,1.595
170,0.9277,inf
180,nan,nan
190,nan,nan
```

Output:
```text
Training log report: tests/nan_loss.csv (30 rows, steps 0-290)
  [NaN/inf] grad_norm first became inf at step 170
  [NaN/inf] loss first became nan at step 180
2 problems found.
```

A few more to try:
```bash
python3 src/checker.py tests/healthy.csv         # No problems found.
python3 src/checker.py tests/stalled_loss.csv    # stall since step 140
python3 src/checker.py tests/grad_spike.csv      # spike at step 200 (25.5x)
python3 src/checker.py tests/bad_row.csv         # skips 2 broken rows, still reports
python3 src/checker.py tests/missing_column.csv  # error: missing column(s): grad_norm
```

### Changing the thresholds

The defaults are a 10-step stall window and a 5x spike factor. You can change both:
```bash
python3 src/checker.py tests/stalled_loss.csv --stall-window 20   # no flag, the stall only lasted 15 steps
python3 src/checker.py tests/grad_spike.csv --spike-factor 30     # no flag, the spike was only 25.5x
python3 src/checker.py --help                                     # shows all options
```

### Sample logs in `tests/`

| File | What's in it |
|---|---|
| `healthy.csv` | Normal run, loss goes down steadily |
| `nan_loss.csv` | grad_norm hits inf at step 170, then everything is nan |
| `stalled_loss.csv` | Loss flattens out around 1.05 after step 140 |
| `grad_spike.csv` | grad_norm jumps to 38.62 at step 200 |
| `bad_row.csv` | Healthy log with one non-numeric row and a half-written last line |
| `empty.csv`, `missing_column.csv` | Edge cases that should give clean errors |

## Repository Structure

```text
src/checker.py   the whole tool
tests/           sample training logs for testing
docs/            Eisenhower matrix and system diagram
```

## Roadmap

MVP (v1.0):
- [x] Set up repo and sample training logs
- [x] Read the CSV into rows of step / loss / grad_norm
- [x] NaN/inf check (first bad step per column)
- [x] Stalled loss check
- [x] Exploding gradient check
- [x] Combine everything into one summary report
- [x] Handle missing file, empty file, missing columns, and bad rows

Schedule feature (built on the `threshold-flags` branch):
- [x] Command-line flags for thresholds (`--stall-window`, `--spike-factor`)

Next:
- [ ] Plot the loss curve and mark where problems happen (`matplotlib`)
- [ ] Save the report as JSON or a text file
- [ ] Watch mode that checks the log while training is still running
- [ ] Handle negative losses in the stall check (some RL losses go below 0, and "2% lower" doesn't work the same way there)

## Demo

Video walkthrough: https://youtu.be/IkY9_846ZoI

## Design Docs

- [Eisenhower Matrix](docs/eisenhower-matrix.pdf)
- [System Diagram (.drawio source)](docs/)

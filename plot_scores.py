# -*- coding: utf-8 -*-
"""
Make a learning-curve plot from a training log.

    python plot_scores.py                      # newest file in logs/
    python plot_scores.py logs/run_XXXX.csv    # a specific run
    python plot_scores.py logs/a.csv --show    # also open a window
"""
import glob
import os
import sys

from training_log import plot_log


def main(argv):
    show = "--show" in argv
    args = [a for a in argv if not a.startswith("--")]
    if args:
        csv_path = args[0]
    else:
        files = glob.glob(os.path.join("logs", "*.csv"))
        if not files:
            print("No log files found in logs/ - run the simulation first.")
            return 1
        csv_path = max(files, key=os.path.getmtime)
    out = plot_log(csv_path, show=show)
    print("Plot saved to", out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

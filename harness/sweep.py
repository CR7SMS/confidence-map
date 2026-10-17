"""Matrix 2 driver: run one (method, model) over label-subsampled variants of
an intent task, k in --ks, --subsets random label subsets per k.

    python -m harness.sweep --task banking77 --method verbalized_numeric \
        --model gemini-flash-lite-latest --ks 2 5 10 20 40 77 --subsets 3 --n 100

The loop is subset-major (subset 0 for every k, then subset 1, ...), so if the
quota runs out you still have a full k-curve for the first subsets. A k equal
to the dataset's label count is the full task (one subset only, and with the
same seed it re-uses the full-task cache, e.g. the 200-item pilot's first
100 items). Each cell is an ordinary harness.run run (cached, resumable,
upserted into the results tables); on a quota/budget stop the sweep stops and
prints its own resume command. Extra arguments after the known ones are
passed to harness.run (e.g. --samples 5).
"""

from __future__ import annotations

import argparse
import sys

from harness import run
from tasks import get_task


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="banking77")
    p.add_argument("--method", default="verbalized_numeric")
    p.add_argument("--model", default="gemini-flash-lite-latest")
    p.add_argument("--ks", type=int, nargs="+", default=[2, 5, 10, 20, 40, 77])
    p.add_argument("--subsets", type=int, default=3)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    a, passthrough = p.parse_known_args(argv)
    n_labels = len(get_task(a.task).all_labels)
    cells = []
    for s in range(a.subsets):
        for k in a.ks:
            if k >= n_labels and s > 0:
                continue  # the full label set has a single "subset"
            cells.append((k, s))
    print(f"sweep: {len(cells)} cells: {cells}")
    for k, s in cells:
        args = ["--task", a.task, "--method", a.method, "--model", a.model, "--n", str(a.n),
                "--seed", str(a.seed)] + (["--k", str(k), "--subset", str(s)] if k < n_labels else []) + passthrough
        code = run.main(args)
        if code != 0:
            cmd = " ".join(["python", "-m", "harness.sweep"] + (argv if argv is not None else sys.argv[1:]))
            print(f"\nSWEEP STOPPED at k={k} subset={s} (harness.run exit {code}). Resume with:\n  {cmd}")
            return code
    print("\nsweep complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())

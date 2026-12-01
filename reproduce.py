#!/usr/bin/env python3
"""ECE201C Project 2 (sliding-window attention): reproduce every result in one shot.

    python reproduce.py                    # everything (about 65 minutes on 8 processes)
    python reproduce.py --jobs 4           # fewer worker processes for the case studies
    python reproduce.py --only figures deck    # only some steps (results must already exist)
    python reproduce.py --skip tests       # everything but some steps
    python reproduce.py --list             # show the steps and what each one writes

Run it from the repository root after the setup in README.md. The steps run in order and
the script stops at the first one that fails:

  tests       the unit tests (pytest)
  required    the required evaluation: batch 16, prompt 8192, output 128 and 256
  studies     every case study (the long step; --jobs sets its worker processes)
  validation  checks against published numbers and against our RTX 3070 measurements
  diff        lines changed against the course branch (needs git; skipped without it)
  figures     every figure of the slides
  deck        the first draft of the slides, built from the files above

Every number and figure of the presentation is written under project2/results/. The deck we
presented (project2/slides/SWA_Project2.pptx|pdf) is the draft of the deck step edited by
hand; no step writes it. The table "Which output is on which slide" in README.md maps the
slides to the files. The simulator is deterministic, so the data files of a rerun should
equal the committed ones; the script says so at the end, file by file.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
RESULTS = REPO / "project2" / "results"
PYTHON = sys.executable

# name, what it is, commands (repository-relative), what it writes
STEPS = [
    ("tests", "Unit tests", [["-m", "pytest", "-q"]], []),
    ("required", "Required evaluation (batch 16, prompt 8192, output 128 and 256)",
     [["project2/run_required_eval.py"]],
     ["project2/results/required_eval.md", "project2/results/required_eval.csv",
      "project2/results/required_eval.json"]),
    ("studies", "Case studies",
     [["project2/make_hardware.py"], ["project2/case_studies.py", "all", "--workers", "{jobs}"]],
     ["project2/results/cs_*.csv", "project2/results/breakdown.json",
      "configs/hardware-config/project2/a100_*.yaml"]),
    ("validation", "Checks against published numbers and our own GPU measurements",
     [["project2/validate_published.py"], ["project2/validate_3070.py"]],
     ["project2/results/validation_published.csv", "project2/results/flash_fit.json",
      "project2/results/prefill_fitted_utilization.csv", "project2/results/validation_3070.csv"]),
    ("diff", "Lines changed against the course branch", [["project2/diff_stat.py"]],
     ["project2/results/diff_stat.json", "project2/results/simulator_changes.diff"]),
    ("figures", "Figures", [["project2/plots.py"]], ["project2/results/figures/*.png"]),
    ("deck", "First draft of the slides", [["project2/slides/build_deck.py"]],
     ["project2/slides/SWA_Project2_generated.pptx"]),
]
NEEDS = {"studies": ["yaml", "pandas"], "figures": ["matplotlib"], "deck": ["pptx", "PIL", "pandas"],
         "tests": ["pytest"]}
INSTALL = "pip install -r requirements.txt -r project2/requirements.txt pytest"


def data_files() -> dict:
    """Hash of every data file under project2/results (figures and the diff are left out:
    a PNG depends on the fonts of the machine, the diff on git's version)."""
    hashes = {}
    for path in sorted(RESULTS.glob("*")):
        if path.suffix in (".csv", ".json", ".md"):
            text = path.read_bytes().replace(b"\r\n", b"\n")
            hashes[path.name] = hashlib.sha256(text).hexdigest()
    return hashes


def expand(patterns) -> list:
    found = []
    for pattern in patterns:
        found.extend(sorted(REPO.glob(pattern)))
    return found


def missing_modules(names) -> list:
    wanted = sorted({module for name in names for module in NEEDS.get(name, [])})
    return [module for module in wanted if importlib.util.find_spec(module) is None]


def run_step(name: str, title: str, commands, jobs: int) -> float:
    print(f"\n=== {name}: {title} " + "=" * max(4, 66 - len(name) - len(title)), flush=True)
    started = time.time()
    if name == "diff" and (shutil.which("git") is None or not (REPO / ".git").exists()):
        print("git or the .git folder is not here: keeping the committed diff_stat.json")
        return 0.0
    for command in commands:
        arguments = [argument.format(jobs=jobs) for argument in command]
        print("$ python " + " ".join(arguments), flush=True)
        completed = subprocess.run([PYTHON, *arguments], cwd=REPO)
        if completed.returncode != 0 and name == "diff":  # for example a shallow clone without the course commit
            print("could not compare with the course commit: keeping the committed diff_stat.json")
            return time.time() - started
        if completed.returncode != 0:
            raise SystemExit(f"\nStep '{name}' failed (exit code {completed.returncode}). Fix it, then continue "
                             f"with: python reproduce.py --only {name} ...")
    return time.time() - started


def main() -> None:
    names = [step[0] for step in STEPS]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=8, help="worker processes for the case studies (default 8)")
    parser.add_argument("--only", nargs="+", choices=names, metavar="STEP", help="run only these steps")
    parser.add_argument("--skip", nargs="+", choices=names, metavar="STEP", default=[], help="leave these steps out")
    parser.add_argument("--list", action="store_true", help="list the steps and their outputs, then stop")
    args = parser.parse_args()

    if args.list:
        for name, title, commands, outputs in STEPS:
            print(f"{name:11s} {title}")
            for command in commands:
                print(f"{'':11s}   $ python {' '.join(command).format(jobs=args.jobs)}")
            for output in outputs:
                print(f"{'':11s}   -> {output}")
        return

    chosen = [step for step in STEPS if step[0] in (args.only or names) and step[0] not in args.skip]
    absent = missing_modules([step[0] for step in chosen])
    if absent:
        raise SystemExit(f"Missing Python packages: {', '.join(absent)}.\nInstall them with:  {INSTALL}")

    before = data_files()
    started = time.time()
    timings = []
    for name, title, commands, _outputs in chosen:
        timings.append((name, run_step(name, title, commands, args.jobs)))

    print("\n=== summary " + "=" * 68)
    for name, seconds in timings:
        print(f"  {name:11s} {seconds / 60:6.1f} min")
    print(f"  {'total':11s} {(time.time() - started) / 60:6.1f} min")

    problems = []
    for name, _title, _commands, outputs in chosen:
        for pattern in outputs:
            files = expand([pattern])
            if not files:
                problems.append(f"{name}: nothing matches {pattern}")
            for path in files:
                if path.stat().st_mtime < started - 1 and name != "diff":
                    problems.append(f"{name}: {path.relative_to(REPO).as_posix()} was not rewritten")
    after = data_files()
    same = sorted(name for name in after if before.get(name) == after[name])
    changed = sorted(name for name in after if name in before and before[name] != after[name])
    new = sorted(name for name in after if name not in before)
    print(f"\nData files under project2/results: {len(same)} identical to the copy that was there before the run, "
          f"{len(changed)} changed, {len(new)} new.")
    for name in changed:
        print(f"  changed: project2/results/{name}")
    for name in new:
        print(f"  new:     project2/results/{name}")
    if changed:
        print("  (See `git diff project2/results`. The committed files were written with Python 3.12; another Python")
        print("   version or platform can change the last digit of a few numbers. Anything larger means this run")
        print("   does not give the numbers on the slides.)")
    if problems:
        print("\nProblems:")
        for problem in problems:
            print("  " + problem)
        raise SystemExit(1)
    print("\nDone. Numbers and tables: project2/results/   figures: project2/results/figures/   "
          "draft slides: project2/slides/SWA_Project2_generated.pptx")
    print("README.md, \"Which output is on which slide\", says where each one is shown.")


if __name__ == "__main__":
    main()

"""Count the simulator lines Project 2 changed against the unmodified course branch.

    python project2/diff_stat.py                 # with git: against the course commit the fork started from
    python project2/diff_stat.py <folder>        # without git: against a folder holding the unmodified branch

Writes project2/results/diff_stat.json (used by the slides) and, with git, the full diff to
project2/results/simulator_changes.diff. Only the simulator's own Python files (the .py files
at the top of the repository that the course branch already had) are compared; project2/,
tests/, configs/ and reproduce.py are additions and are listed separately.
"""

from __future__ import annotations

import difflib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).resolve().parent / "results"
BASE = "ce9bfe7dacbc9cfda8a8338afc9d994b16d40c9c"  # branch `course` of gkarfakis19/Rapid-LLM when we started


def git(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], cwd=REPO, check=True, capture_output=True, text=True,
                          encoding="utf-8").stdout


def from_git() -> dict:
    files = [name for name in git("ls-tree", "--name-only", BASE).splitlines() if name.endswith(".py")]
    per_file = {}
    for line in git("diff", "--no-ext-diff", "--numstat", BASE, "--", *files).splitlines():
        added, removed, name = line.split("\t")
        per_file[name] = {"added": int(added), "removed": int(removed)}
    diff = git("diff", "--no-ext-diff", "--no-color", "--full-index", BASE, "--", *sorted(per_file))
    (RESULTS / "simulator_changes.diff").write_bytes(diff.encode("utf-8"))
    return per_file


def from_folder(pristine: Path) -> dict:
    per_file = {}
    for path in sorted(REPO.glob("*.py")):
        original = pristine / path.name
        if not original.exists():
            continue
        old = original.read_text(encoding="utf-8").splitlines()
        new = path.read_text(encoding="utf-8").splitlines()
        added = removed = 0
        for line in difflib.unified_diff(old, new, lineterm="", n=0):
            if line.startswith("+") and not line.startswith("+++"):
                added += 1
            elif line.startswith("-") and not line.startswith("---"):
                removed += 1
        if added or removed:
            per_file[path.name] = {"added": added, "removed": removed}
    return per_file


def main() -> None:
    if len(sys.argv) > 2:
        raise SystemExit(__doc__)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) == 2:
        per_file = from_folder(Path(sys.argv[1]))
    else:
        try:
            per_file = from_git()
        except (OSError, subprocess.CalledProcessError) as error:
            raise SystemExit(f"git could not compare with the course commit {BASE[:7]} ({error}).\n"
                             "Pass a folder holding the unmodified branch instead.")
    for name, counts in sorted(per_file.items()):
        print(f"{name:32s} +{counts['added']:<4d} -{counts['removed']}")
    new_files = sorted(
        str(path.relative_to(REPO)).replace("\\", "/")
        for pattern in ("reproduce.py", "project2/*.py", "project2/slides/*.py", "tests/test_sliding_window.py",
                        "configs/*/project2/*.yaml")
        for path in REPO.glob(pattern)
    )
    stat = {
        "base": BASE[:7],
        "files": len(per_file),
        "added": sum(item["added"] for item in per_file.values()),
        "removed": sum(item["removed"] for item in per_file.values()),
        "per_file": dict(sorted(per_file.items())),
        "new_files": new_files,
    }
    (RESULTS / "diff_stat.json").write_text(json.dumps(stat, indent=2) + "\n", encoding="utf-8")
    print(f"{stat['files']} files, +{stat['added']} / -{stat['removed']} lines; {len(new_files)} new files")


if __name__ == "__main__":
    main()

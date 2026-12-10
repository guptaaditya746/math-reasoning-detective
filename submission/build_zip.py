"""Package solution.py and the pure-Python modules into a submission ZIP.

Usage: python submission/build_zip.py out.zip [--small]
The official runtime has no kedro, so only modules without it are included.
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "math_reasoning_detective"
INCLUDED = ("__init__.py", "answers.py", "h22_rule.py", "perturbations.py", "sampling.py")


def main():
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "submission.zip")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(ROOT / "submission" / "solution.py", "solution.py")
        for name in INCLUDED:
            archive.write(PACKAGE / name, f"math_reasoning_detective/{name}")
        if "--small" in sys.argv:
            archive.writestr("small.txt", "")  # Small Model Track marker
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()

"""Code version for submission manifests. `git archive` fills COMMIT in (see .gitattributes: export-subst),
so the Colab code zips know which commit they were built from; in a checkout it falls back to git."""
import subprocess
from pathlib import Path

COMMIT = "$Format:%h$"


def code_version() -> str:
    if not COMMIT.startswith("$"):
        return COMMIT
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).resolve().parent,
                             capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=Path(__file__).resolve().parent, capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"

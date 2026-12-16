import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ["src", "tests", "scripts"]
STEPS = {
    "format": ["black", "--check", "--quiet", *CODE],
    "lint": ["ruff", "check", *CODE],
    "types": ["mypy", "src"],
    "tests": ["pytest"],
}


def main() -> int:
    """Run every check, then list the ones that failed. CI and the pre-push hook both run this."""
    failed = []
    for name, (module, *args) in STEPS.items():
        print(f"== {name}", flush=True)
        if subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT).returncode:
            failed.append(name)
    print(f"FAILED: {', '.join(failed)}" if failed else "All checks passed.")
    return len(failed)


if __name__ == "__main__":
    sys.exit(main())

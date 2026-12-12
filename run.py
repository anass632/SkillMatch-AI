"""Launch the SkillMatch AI web application.

Usage:
    python run.py                     # http://localhost:8501
    python run.py --server.port 8502  # any extra option is passed to Streamlit
"""

import subprocess
import sys
from pathlib import Path

APP_PATH = Path(__file__).resolve().parent / "app" / "main.py"


def main() -> int:
    command = [sys.executable, "-m", "streamlit", "run", str(APP_PATH), *sys.argv[1:]]
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())

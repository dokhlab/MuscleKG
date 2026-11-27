import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run_py(*args, env_extra=None, cwd=None, timeout=300):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", **(env_extra or {}))
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, encoding="utf-8",
                          env=env, cwd=cwd or Path.home(), timeout=timeout)

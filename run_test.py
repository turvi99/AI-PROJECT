"""Stage 3: Evaluate RL-fine-tuned model on 1,000 molecules via evaluate_models.py."""

import subprocess
import sys
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    cmd = [sys.executable, os.path.join(ROOT, "evaluate_models.py"), "--models", "rl"] + sys.argv[1:]
    raise SystemExit(subprocess.call(cmd))

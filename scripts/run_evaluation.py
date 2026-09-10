"""
Evaluation Runner Script.
Runs the complete benchmark suite across Baseline 1, Baseline 2, and the Proposed Agent
on the Golden Evaluation Set.
"""
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate import run_full_evaluation

if __name__ == "__main__":
    run_full_evaluation()

"""Run the portable scoring, evaluation and policy tests and the synthetic demo."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    ["-m", "unittest", "discover", "-s", "tests", "-v"],
    ["-m", "unittest", "discover", "-s", "competitive", "-p", "test_*.py", "-v"],
    ["-m", "unittest", "advanced_research.test_acoustics", "-v"],
    ["scripts/demo.py"],
    ["scripts/waveform_demo.py"],
]
for step in STEPS:
    subprocess.run([sys.executable, *step], cwd=ROOT, check=True)

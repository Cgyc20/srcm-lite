import sys
from pathlib import Path

# the shared test systems live in verification/systems.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))

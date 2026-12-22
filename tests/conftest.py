import os
from pathlib import Path

# Tests use paths relative to the project root.
os.chdir(Path(__file__).resolve().parents[1])

import os

# Supervisor tests spawn `python -m ldkit worker ...`: make the source tree importable there even when not pip-installed.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["PYTHONPATH"] = ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")

# The fused Triton scan is tested on CPU with Triton's interpreter. The variable must be set BEFORE triton is first imported.
os.environ.setdefault("TRITON_INTERPRET", "1")

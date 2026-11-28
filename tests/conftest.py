import os

# Supervisor tests spawn `python -m ldkit worker ...`: make the source tree importable there even when not pip-installed.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["PYTHONPATH"] = ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")

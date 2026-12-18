import pathlib
import sys

# lets the tests import reference.py, the independent eclipse model
sys.path.insert(0, str(pathlib.Path(__file__).parent))

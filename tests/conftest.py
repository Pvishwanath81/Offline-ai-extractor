"""pytest configuration — ensure project root is on sys.path so that
`from src.xxx import yyy` works from any test file without installing the package."""
import sys
from pathlib import Path

# Project root is one level above the tests/ directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

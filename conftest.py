"""
conftest.py
===========
pytest configuration file to add the project root to sys.path.
This allows tests to import from the 'src' package.
"""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

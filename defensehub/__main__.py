"""Module entry point for `python -m defensehub`."""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())

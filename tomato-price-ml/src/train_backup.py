"""Training entry point for the tomato price project.

This module is kept lightweight and simply delegates to the linear regression
Member A training workflow; the full project model runner lives in src/models.py.
"""

from src.lr_model import run


if __name__ == "__main__":
    run()


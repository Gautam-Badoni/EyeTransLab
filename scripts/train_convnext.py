
"""Train ConvNeXt-Tiny for EyeTransLab."""

from pathlib import Path
import os
import sys

# Get the project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Add project root to Python import path
sys.path.insert(0, str(PROJECT_ROOT))

# Ensure relative paths work correctly
os.chdir(PROJECT_ROOT)

from src.train import train

if __name__ == "__main__":
    train("convnext", "configs/convnext_tiny.yaml")

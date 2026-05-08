#!/usr/bin/env python3.12
import subprocess
import sys

# Install packages with proper flags
packages = [
    'numpy',
    'pandas', 
    'tensorflow',
    'mediapipe',
    'joblib',
    'opencv-python',
    'scikit-learn'
]

print("Installing required packages...")
for package in packages:
    print(f"\nInstalling {package}...")
    result = subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '--break-system-packages', '--upgrade', package],
        capture_output=False
    )
    if result.returncode != 0:
        print(f"Warning: Failed to install {package}, but continuing...")

print("\n✓ Installation complete!")
print("\nVerifying imports...")
try:
    import cv2
    print("✓ cv2 imported successfully")
    import mediapipe as mp
    print("✓ mediapipe imported successfully")
    import numpy
    print("✓ numpy imported successfully")
    import joblib
    print("✓ joblib imported successfully")
    print("\nAll imports successful! Ready to run app.py")
except ImportError as e:
    print(f"✗ Import failed: {e}")
    sys.exit(1)

"""Brainiac simulation engine (S3). Content lives in ../content; this package reads it, never copies it."""
from pathlib import Path

CONTENT = Path(__file__).resolve().parents[2] / "content"

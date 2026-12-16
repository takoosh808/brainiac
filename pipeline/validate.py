"""Validate content files (B-3 now; CI from B-12). Exit code 1 on any failure."""
import sys
from brainiac_engine import presets

try:
    doc = presets.load()
except (presets.InvalidPresets, ValueError) as e:
    sys.exit(f"INVALID: {e}")
print(f"OK: presets.yaml ({len(doc['presets'])} preset(s)) matches presets.schema.json and the cross-field rules")

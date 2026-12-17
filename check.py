"""Run every fast check in one command; exit 1 if any fails. Run before each commit:
    spike/.venv/Scripts/python check.py
Slow science checks (BOLD, rate and stimulation batches) are separate: see spike/FINDINGS.md."""
import ast
import importlib
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPIKE = ROOT / "spike"
PY = sys.executable
NPM = "npm.cmd" if sys.platform == "win32" else "npm"


def local_imports_resolve():
    """Each `from <spike module> import names` in spike/*.py names something that exists."""
    sys.path.insert(0, str(SPIKE))
    local = {p.stem for p in SPIKE.glob("*.py")}
    bad = []
    for path in sorted(SPIKE.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module in local:
                mod = importlib.import_module(node.module)
                bad += [f"{path.name}: {node.module}.{a.name}" for a in node.names if not hasattr(mod, a.name)]
    if bad:
        raise AssertionError("unresolved imports: " + ", ".join(bad))


def schema_export_current():
    """Regenerating content/schemas from the Zod contracts changes nothing (catches an edit without an export)."""
    files = sorted((ROOT / "content" / "schemas").glob("*.json"))
    before = {f: f.read_bytes() for f in files}
    r = subprocess.run([NPM, "run", "-s", "export-schemas"], cwd=ROOT / "packages" / "learning", capture_output=True, text=True)
    if r.returncode:
        raise AssertionError((r.stdout + r.stderr).strip()[-800:])
    stale = [f.name for f in files if f.read_bytes() != before[f]]
    if stale:
        raise AssertionError(f"was stale, now regenerated: {stale}. Review the diff and commit it.")


CHECKS = [
    ("schema export matches Zod", schema_export_current, ROOT),
    ("presets.yaml validates", [[PY, "pipeline/validate.py"]], ROOT),
    ("preset tests T1-T2 + rejections", [[PY, "tests/test_als_preset.py"]], ROOT),
    ("fast simulation kernel is bit-identical", [[PY, "tests/test_fastaln.py"]], ROOT),
    ("determinism", [[PY, "test_determinism.py"]], SPIKE),
    ("stimulation (B-6): pure tests", [[PY, "tests/test_stimulation.py"]], ROOT),
    ("stimulation (B-6): pulses land in neurolib", [[PY, "tests/test_pulse_landing.py"]], ROOT),
    ("measures (P-1)", [[PY, "tests/test_measures.py"]], ROOT),
    ("probe rules and table (P-7)", [[PY, "tests/test_probe.py"]], ROOT),
    ("area text quote check (B-23)", [[PY, "tests/test_area_text.py"]], ROOT),
    ("web page rules (P-3)", [[NPM, "run", "-s", "test"]], ROOT / "web"),
    ("precompute shapes (P-2)", [[PY, "tests/test_precompute.py"]], ROOT),
    ("spike imports resolve", local_imports_resolve, SPIKE),
]

failed = []
for name, steps, cwd in CHECKS:
    t = time.perf_counter()
    try:
        if callable(steps):
            steps()
        else:
            for cmd in steps:
                r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
                if r.returncode:
                    raise AssertionError((r.stdout + r.stderr).strip()[-800:])
        print(f"PASS  {name}  ({time.perf_counter() - t:.1f} s)", flush=True)
    except Exception as e:  # report every failing check, not only the first
        failed.append(name)
        print(f"FAIL  {name}\n      {e}", flush=True)

print(f"\n{len(CHECKS) - len(failed)} of {len(CHECKS)} checks passed")
sys.exit(1 if failed else 0)

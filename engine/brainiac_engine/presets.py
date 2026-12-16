"""Load content/presets.yaml and turn a preset's severity step into a model change (ADR 0006, ADR 0007).

load() checks the generated JSON Schema, then the rules JSON Schema cannot express, and raises on any failure.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import jsonschema
import numpy as np
import yaml
from . import CONTENT
from .regions import REGIONS, indices

N = len(REGIONS)
RUN_MS, SKIP_MS = 10_000, 2_000  # run settings, not disorder content (ADR 0008); run_key hashes `duration`, so a change reruns all


class InvalidPresets(ValueError):
    pass


@dataclass(frozen=True)
class ModelChange:
    """Everything a preset may change (ADR 0006): per-region extra input, and per-region connection keep factors."""
    ext_exc_current: np.ndarray  # (N, 1), mV/ms
    ext_inh_current: np.ndarray  # (N, 1), mV/ms
    keep: np.ndarray             # (N,), a connection W_ij is multiplied by keep_i * keep_j


def load(path: Path = CONTENT / "presets.yaml") -> dict:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    schema = json.loads((CONTENT / "schemas" / "presets.schema.json").read_text(encoding="utf-8"))
    try:
        jsonschema.validate(doc, schema)
    except jsonschema.ValidationError as e:
        raise InvalidPresets(f"{path.name}: {e.message} at {list(e.absolute_path)}") from e
    ids = [p["id"] for p in doc["presets"]]
    if len(set(ids)) != len(ids):
        raise InvalidPresets(f"duplicate preset ids {ids}")
    dt = doc["baseline"]["params"]["dt"]
    for preset in doc["presets"]:
        _check(preset, dt)
    return doc


def _check(p: dict, dt: float) -> None:
    where = f"preset {p['id']}"
    sev, stim, target = p["axes"]
    indices(target["values"])
    if any(b <= a for a, b in zip(sev["values"], sev["values"][1:])):
        raise InvalidPresets(f"{where}: severity values must strictly increase: {sev['values']}")
    if not (CONTENT.parent / p["expected_signature"]["test"]).is_file():
        raise InvalidPresets(f"{where}: expected_signature.test not found: {p['expected_signature']['test']}")
    block = (p.get("stimulation") or {}).get("tms")
    if ("tms" in stim["values"]) != (block is not None):
        raise InvalidPresets(f"{where}: stimulation.tms is required exactly when the stim axis has tms")
    if block:
        _check_tms(where, block, dt)
    m = p["mechanism"]
    if m["kind"] == "als":
        indices(m["drive_regions"])
        seen: set[str] = set()
        for stage in m["stages"]:
            indices(stage["regions"])
            overlap = seen & set(stage["regions"])
            if overlap:
                raise InvalidPresets(f"{where}: regions in two stages: {sorted(overlap)}")
            seen |= set(stage["regions"])
        ids = [s["id"] for s in m["stages"]]
        if len(set(ids)) != len(ids):
            raise InvalidPresets(f"{where}: duplicate stage ids {ids}")
        if len(m["steps"]) != len(sev["values"]):
            raise InvalidPresets(f"{where}: {len(m['steps'])} steps but {len(sev['values'])} severity values")
        previous: set[str] = set()
        for i, step in enumerate(m["steps"]):
            weak = step["weakened_stages"]
            if len(set(weak)) != len(weak):
                raise InvalidPresets(f"{where}: step {i} repeats a stage: {weak}")
            unknown = set(weak) - set(ids)
            if unknown:
                raise InvalidPresets(f"{where}: step {i} weakens unknown stages {sorted(unknown)}")
            if not previous <= set(weak):  # ADR 0007: stages accumulate with severity
                raise InvalidPresets(f"{where}: step {i} drops stages weakened earlier: {sorted(previous - set(weak))}")
            previous = set(weak)
        s0 = m["steps"][0]  # compare the fields that define "healthy", so a new per-step field does not break this
        if s0["drive_k"] != 0 or s0["weakened_stages"] or sev["values"][0] != 0:
            raise InvalidPresets(f"{where}: step 0 must be the healthy baseline")


def _whole(x: float, dt: float) -> bool:
    return abs(x / dt - round(x / dt)) < 1e-9  # a % check fails on floats: 60 % 0.2 is about 0.2


def _check_tms(where: str, w: dict, dt: float) -> None:
    """ADR 0008 loader rules that JSON Schema cannot express."""
    for key in ("start_ms", "burst_every_ms", "pulse_every_ms", "pulse_width_ms", "evoked_window_ms"):
        if not _whole(w[key], dt):
            raise InvalidPresets(f"{where}: stimulation.tms.{key} = {w[key]} is not a whole multiple of dt = {dt} ms")
    if w["start_ms"] < SKIP_MS:
        raise InvalidPresets(f"{where}: stimulation.tms starts before the {SKIP_MS} ms skipped as warm-up")
    if w["evoked_window_ms"] > w["burst_every_ms"]:
        raise InvalidPresets(f"{where}: evoked windows would overlap (window > burst_every_ms)")
    if w["start_ms"] + (w["bursts"] - 1) * w["burst_every_ms"] + w["evoked_window_ms"] > RUN_MS:
        raise InvalidPresets(f"{where}: the last evoked window runs past the {RUN_MS} ms run")
    if w["pulses_per_burst"] * w["pulse_every_ms"] > w["burst_every_ms"]:
        raise InvalidPresets(f"{where}: a burst of pulses is longer than burst_every_ms")
    if w["pulse_width_ms"] >= w["pulse_every_ms"]:
        raise InvalidPresets(f"{where}: pulse_width_ms must be less than pulse_every_ms, or pulses merge")


def preset(doc: dict, preset_id: str) -> dict:
    for p in doc["presets"]:
        if p["id"] == preset_id:
            return p
    raise KeyError(preset_id)


def model_change(p: dict, step: int, baseline: dict) -> ModelChange:
    m = p["mechanism"]
    if m["kind"] != "als":
        raise NotImplementedError(m["kind"])
    if not 0 <= step < len(m["steps"]):
        raise ValueError(f"step {step} out of range 0..{len(m['steps']) - 1}")
    s = m["steps"][step]
    exc, inh, keep = np.zeros((N, 1)), np.zeros((N, 1)), np.ones(N)
    drive = indices(m["drive_regions"])
    exc[drive] = s["drive_k"] * baseline["params"]["mue_ext_mean"]
    inh[drive] = -s["drive_k"] * baseline["params"]["mui_ext_mean"]
    stages = {st["id"]: st["regions"] for st in m["stages"]}
    for sid in s["weakened_stages"]:
        keep[indices(stages[sid])] = m["keep"]
    return ModelChange(exc, inh, keep)


def apply_keep(cmat: np.ndarray, keep: np.ndarray) -> np.ndarray:
    return cmat * np.outer(keep, keep)


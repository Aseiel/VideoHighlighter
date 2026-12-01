"""Decide where each live-capture signal runs: NPU first, then GPU/CPU, then
(Pro) another machine on the pool.

A live capture runs one or more *signals* next to OBS while it records — object
detection today, taught actions and others later. A signal is a model (or a
handful) sampled at some rate. The question is not "can the NPU run this one
signal", but "can the NPU run ALL the signals the user asked for at once",
because an accelerator runs one model at a time and splits its seconds between
them.

``npu_obs/budget.py`` measured that rule on real hardware: the NPU time-slices,
it does not run two models in parallel, so a device carries a set of models
exactly when

    Σ (rate_i × latency_i)  ≤  1

— the share of each second a model's inferences need, summed over the models,
has to leave the device something to spare. This module turns that rule into a
placement:

  1. Fit as many signals as will fit on the NPU, within ``headroom`` of a whole
     device (leave a margin: the NPU clocks down between samples, so measured
     paced latency already runs ~2× flat-out — see the budget notes).
  2. A signal that will not fit — or any signal on a machine with no NPU — falls
     to the next device in its chain: GPU, then CPU, then, in Pro, a remote
     machine on the pool.
  3. Nothing is placed silently. The plan says where every signal runs, why it
     left the NPU, and what share of each device the result asks for — the same
     "no silent fallback" the NPU detector and encoder already keep.

Content-neutral by construction: a signal is a *name*, a *rate* and a cost per
device. What any underlying model recognises is the model's business and is
named nowhere here.

The costs are the one thing this module cannot invent. :func:`measured_costs`
loads them from a ``npu_obs.budget`` JSON run on the machine in hand; without
one, :data:`SEED_COSTS` carries rough per-device seeds (p95 seconds per
inference) so a plan can still be drawn, marked as estimates. Re-measure for the
real answer — latencies vary several-fold between an NPU, an iGPU and a CPU, and
between machines.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

# Device kinds, as OpenVINO names them (a specific GPU may be "GPU.1"; we key on
# the kind). A remote machine is "REMOTE:<id>" so the pool can carry several.
NPU = "NPU"
GPU = "GPU"
CPU = "CPU"
REMOTE = "REMOTE"

DEFAULT_CHAIN: tuple[str, ...] = (NPU, GPU, CPU)


def remote_target(machine: str, kind: str) -> str:
    """``REMOTE:<host:port>/<kind>``: one device kind on one pool machine."""
    return f"{REMOTE}:{machine}/{kind}"


def remote_kind(target: str) -> str:
    """The device kind a remote target names ("" for a bare ``REMOTE:<id>``)."""
    if not target.startswith(REMOTE + ":") or "/" not in target:
        return ""
    return target.rsplit("/", 1)[1]


def remote_machine(target: str) -> str:
    """``host:port`` of a remote target."""
    rest = target[len(REMOTE) + 1:] if target.startswith(REMOTE + ":") else target
    return rest.rsplit("/", 1)[0] if "/" in rest else rest


def describe_device(dev: str) -> str:
    """"NPU", or "NPU of DESKTOP-1" for a remote target, for people."""
    if not dev.startswith(REMOTE + ":"):
        return dev
    host = remote_machine(dev).rsplit(":", 1)[0]
    kind = remote_kind(dev)
    return f"{kind} of {host}" if kind else host
# Leave the NPU a margin rather than filling it: paced latency already runs
# about twice flat-out because the device clocks down between samples, and a
# game + OBS want their own slice. 0.75 = use at most three-quarters.
DEFAULT_HEADROOM = 0.75

# Rough per-inference seconds (p95) by signal family and device, to seed a plan
# before anything is measured on the machine in hand. NPU figures are from the
# Core Ultra 7 265K run (docs/plans/2026-11-25-npu-live-capture.md); GPU/CPU are
# order-of-magnitude estimates only — MEASURE with npu_obs.budget for real ones.
SEED_COSTS: dict[str, dict[str, float]] = {
    # object detection, full 1080p frame including resize + decode + NMS
    "object/nano": {NPU: 0.009, GPU: 0.006, CPU: 0.030},
    "object/tiny": {NPU: 0.011, GPU: 0.008, CPU: 0.045},
    "object/s":    {NPU: 0.028, GPU: 0.016, CPU: 0.120},
    # the shared SigLIP2 frame encoder, one person crop
    "encoder":     {NPU: 0.022, GPU: 0.030, CPU: 0.077},
}


# --------------------------------------------------------------------------- #
# A signal and its cost
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Signal:
    """One thing to run live, and what it costs per device.

    ``rate`` is inferences per second the signal needs (a detector sampled every
    0.25 s is 4/s; the action encoder is 4 frames per 2.5 s per crop = 1.6/s per
    crop). ``costs`` maps a device kind to seconds per inference there; a device
    missing from ``costs`` cannot run this signal and is skipped in the chain.
    ``chain`` is the order of device kinds to try. ``remote`` lets the signal
    spill to a machine on the pool (Pro) when nothing local fits.
    """
    name: str
    rate: float
    costs: dict[str, float]
    chain: tuple[str, ...] = DEFAULT_CHAIN
    remote: bool = False

    def share_on(self, kind: str) -> Optional[float]:
        """Fraction of one device of ``kind`` this signal asks for per second,
        or None when that kind cannot run it."""
        per = self.costs.get(kind)
        return None if per is None else self.rate * per


# --------------------------------------------------------------------------- #
# The plan
# --------------------------------------------------------------------------- #
@dataclass
class Placement:
    signal: str
    device: str            # device the signal was put on ("" when unplaced)
    share: float           # fraction of that device it asks for
    reason: str            # human-readable: why here

    def line(self) -> str:
        if self.device:
            return f"{self.signal:22s} → {self.device:9s} {self.share * 100:4.0f}%  ({self.reason})"
        return f"{self.signal:22s}   ✖ unplaced  ({self.reason})"


@dataclass
class DevicePlan:
    device: str
    load: float = 0.0              # Σ shares placed on this device
    signals: list[str] = field(default_factory=list)

    def over(self, headroom: float) -> bool:
        return self.load > headroom + 1e-9


@dataclass
class Plan:
    headroom: float
    placements: list[Placement] = field(default_factory=list)
    devices: dict[str, DevicePlan] = field(default_factory=dict)

    @property
    def unplaced(self) -> list[str]:
        return [p.signal for p in self.placements if not p.device]

    @property
    def fits(self) -> bool:
        return not self.unplaced and not any(d.over(self.headroom)
                                             for d in self.devices.values())

    def on(self, signal: str) -> Optional[Placement]:
        return next((p for p in self.placements if p.signal == signal), None)

    def summary(self) -> str:
        lines = [p.line() for p in self.placements]
        for dev, d in self.devices.items():
            flag = "  ⚠️ over budget" if d.over(self.headroom) else ""
            lines.append(f"[{dev}] {d.load * 100:.0f}% of a device"
                         f" ({len(d.signals)} signal{'s' if len(d.signals) != 1 else ''}){flag}")
        return "\n".join(lines)


def plan(signals: Sequence[Signal], available: Sequence[str],
         headroom: float = DEFAULT_HEADROOM,
         remote: Sequence[str] = ()) -> Plan:
    """Place ``signals`` on the ``available`` device kinds under the budget.

    ``available`` is the device kinds this machine has, e.g. ``("NPU", "GPU",
    "CPU")`` or ``("CPU",)`` on a machine with no NPU. ``remote`` names remote
    devices a ``remote`` signal may spill to, each already a ``"REMOTE:<id>"``
    (the GPU pool, Pro). Heavier signals are placed first so they claim the NPU
    before the light ones crowd it out.

    A remote NPU (``remote_target(machine, "NPU")``) is tried right after this
    machine's own NPU and before its GPU: the point of the NPU is to leave the
    game and OBS their graphics card, and another PC's NPU does that too. Other
    remote targets stay the last resort, when nothing here fits.
    """
    local = list(dict.fromkeys(available))          # de-dup, keep order
    result = Plan(headroom=headroom)

    def device_plan(dev: str) -> DevicePlan:
        return result.devices.setdefault(dev, DevicePlan(dev))

    # Heaviest first (by its cheapest available share), so the expensive signal
    # gets first claim on the accelerator and a light one does not strand it.
    def weight(s: Signal) -> float:
        shares = [s.share_on(k) for k in s.chain if k in local]
        shares = [x for x in shares if x is not None]
        return max(shares) if shares else 0.0

    for sig in sorted(signals, key=weight, reverse=True):
        candidates = [k for k in sig.chain if k in local and sig.share_on(k) is not None]
        remote_targets = list(remote) if sig.remote else []
        remote_npus = [r for r in remote_targets if remote_kind(r) == NPU]
        remote_rest = [r for r in remote_targets if r not in remote_npus]
        placed = False

        # The chain, with another PC's NPU right after this one's.
        slots: list[tuple[str, str]] = []
        for kind in sig.chain:
            if kind in candidates:
                slots.append((kind, kind))
            if kind == NPU and sig.share_on(NPU) is not None:
                slots += [(r, NPU) for r in remote_npus]

        # 1) first device in the chain where it still fits within headroom
        skipped_full: list[str] = []
        for dev, kind in slots:
            share = sig.share_on(kind)
            assert share is not None
            dp = device_plan(dev)
            if dp.load + share <= headroom + 1e-9:
                upto = sig.chain.index(kind) + (1 if dev != kind else 0)
                missing = [k for k in sig.chain[:upto] if k not in local]
                reason = _why(describe_device(dev), missing, skipped_full)
                _assign(result, dp, sig.name, dev, share, reason)
                placed = True
                break
            skipped_full.append(describe_device(dev))

        # 2) nothing local fit → a remote machine, if allowed
        if not placed and remote_rest:
            # a remote machine runs it at its own kind's cost; a bare
            # "REMOTE:<id>" at the GPU cost (the pool is GPUs)
            target = min(remote_rest, key=lambda r: device_plan(r).load)
            share = sig.share_on(remote_kind(target) or GPU)
            if share is None:
                share = next((sig.share_on(k) for k in sig.chain
                              if sig.share_on(k) is not None), 0.0) or 0.0
            dp = device_plan(target)
            _assign(result, dp, sig.name, target, share,
                    "NPU/local full → another machine" if skipped_full else "sent to the pool")
            placed = True

        # 3) still nothing → put it on the last candidate anyway, over budget,
        #    rather than dropping it silently; the plan flags it.
        if not placed and candidates:
            kind = candidates[-1]
            share = sig.share_on(kind) or 0.0
            dp = device_plan(kind)
            _assign(result, dp, sig.name, kind, share,
                    "no device had room — over budget here")
            placed = True

        # 4) truly nothing can run it (no device in its chain exists here)
        if not placed:
            want = "/".join(sig.chain)
            have = ", ".join(local) or "no devices"
            result.placements.append(Placement(
                sig.name, "", 0.0,
                f"needs {want}; this machine has {have}"))

    # keep placements in the caller's signal order, not weight order
    order = {s.name: i for i, s in enumerate(signals)}
    result.placements.sort(key=lambda p: order.get(p.signal, 0))
    return result


def _assign(result: Plan, dp: DevicePlan, name: str, dev: str,
            share: float, reason: str) -> None:
    dp.load += share
    dp.signals.append(name)
    result.placements.append(Placement(name, dev, share, reason))


def _why(kind: str, missing: Sequence[str], skipped_full: Sequence[str]) -> str:
    """Why ``kind``: the earlier devices this machine lacks, then those that
    were full. "GPU fits" alone hid that the NPU was never there."""
    parts = [f"no {k} here" for k in missing]
    if skipped_full:
        parts.append(f"{'/'.join(skipped_full)} full")
    return " · ".join(parts) + f" → {kind}" if parts else f"{kind} fits"


# --------------------------------------------------------------------------- #
# Costs: measured, or seeded
# --------------------------------------------------------------------------- #
def measured_costs(budget_json: str) -> dict[str, float]:
    """Per-inference seconds for the object detector and encoder, read from a
    ``npu_obs.budget --json`` run (so, the device that run named). Falls back to
    the "alone, flat out" p95 for whatever models the run tested. Keys look like
    ``object/tiny`` and ``encoder``; only the device the run used is filled in.
    """
    with open(budget_json, encoding="utf-8") as fh:
        report = json.load(fh)
    device = str(report.get("device", NPU))
    out: dict[str, float] = {}
    for row in report.get("alone", []):
        name = str(row.get("name", ""))
        p95 = float(row.get("p95_ms", 0.0)) / 1000.0
        if "1080p frame" in name and name.startswith("yolox_"):
            size = name.split("yolox_", 1)[1].split()[0].strip("_")
            out[f"object/{size}"] = p95
        elif "encoder" in name.lower() and "crop" in name.lower():
            out["encoder"] = p95
    return {"device": device, **out}  # device under its own key for the caller


def object_signal(size: str = "tiny", interval: float = 0.25,
                  costs: Optional[dict[str, float]] = None,
                  chain: tuple[str, ...] = DEFAULT_CHAIN,
                  remote: bool = False) -> Signal:
    """The object-detection signal: a YOLOX of ``size`` sampled every
    ``interval`` seconds. ``costs`` overrides the per-device seconds (e.g. from
    :func:`measured_costs`); otherwise :data:`SEED_COSTS` for that size are used.
    """
    per = dict(costs) if costs else dict(SEED_COSTS.get(f"object/{size}", SEED_COSTS["object/tiny"]))
    return Signal(name=f"object detection (yolox_{size} @ {interval:g}s)",
                  rate=1.0 / max(interval, 1e-3), costs=per, chain=chain, remote=remote)


def encoder_signal(crops: int = 1, frames: int = 4, stride_s: float = 2.5,
                   costs: Optional[dict[str, float]] = None,
                   chain: tuple[str, ...] = DEFAULT_CHAIN,
                   remote: bool = False) -> Signal:
    """The taught-action signal: the shared frame encoder at the action head's
    cadence (``frames`` per ``stride_s`` per person crop)."""
    per = dict(costs) if costs else dict(SEED_COSTS["encoder"])
    rate = frames * max(1, crops) / max(stride_s, 1e-3)
    return Signal(name=f"taught action (encoder ×{crops})",
                  rate=rate, costs=per, chain=chain, remote=remote)


def available_devices() -> list[str]:
    """Device kinds OpenVINO sees here, ordered NPU, GPU, CPU. Empty when
    OpenVINO is missing (then a caller should treat it as CPU-only)."""
    try:
        import openvino as ov  # lazy
        devs = ov.Core().available_devices
    except Exception:  # noqa: BLE001 - no OpenVINO is "nothing to offer"
        return []
    kinds: list[str] = []
    for want in (NPU, GPU, CPU):
        if any(d == want or d.startswith(want + ".") for d in devs):
            kinds.append(want)
    return kinds

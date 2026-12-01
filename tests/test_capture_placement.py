"""Device placement for live capture signals (modules/capture/placement.py).

Checks the budget rule Σ(rate×latency) ≤ headroom decides placement: the NPU
carries what fits, the rest falls down each signal's chain (GPU, CPU) or, in
Pro, to a machine on the pool. Pure Python — no OpenVINO, no OBS, no Qt.
"""
from modules.capture import placement as p
from modules.capture.placement import CPU, GPU, NPU, Signal, plan


def test_light_signals_both_sit_on_the_npu():
    # object detection every 0.25 s (4/s × 11 ms) + encoder ×1 (1.6/s × 22 ms):
    # ~4.4% + ~3.5% of the NPU — both fit with room to spare.
    sigs = [p.object_signal("tiny", 0.25), p.encoder_signal(crops=1)]
    result = plan(sigs, available=[NPU, GPU, CPU])
    assert result.fits
    assert {pl.device for pl in result.placements} == {NPU}
    assert result.devices[NPU].load < 0.1


def test_second_signal_spills_when_the_npu_is_full():
    # Two signals that each want 60% of the NPU: the first takes it, the second
    # does not fit under the 0.75 headroom and falls to the GPU.
    heavy = {NPU: 0.60, GPU: 0.30, CPU: 1.0}
    a = Signal("a", rate=1.0, costs=dict(heavy))
    b = Signal("b", rate=1.0, costs=dict(heavy))
    result = plan([a, b], available=[NPU, GPU, CPU], headroom=0.75)
    assert result.on("a").device == NPU
    assert result.on("b").device == GPU          # NPU full → next in chain
    assert "full" in result.on("b").reason
    assert result.fits


def test_no_npu_falls_to_the_cpu():
    sigs = [p.object_signal("tiny", 0.25)]
    result = plan(sigs, available=[CPU])          # a machine with no NPU/GPU
    pl = result.on(sigs[0].name)
    assert pl.device == CPU
    assert "CPU" in pl.reason


def test_the_reason_says_the_npu_is_missing_not_that_the_gpu_fits():
    # This dev PC (Ryzen + Arc) has no NPU: "GPU fits" read as if the NPU had
    # been weighed and found full.
    sigs = [p.object_signal("tiny", 0.25)]
    pl = plan(sigs, available=[GPU, CPU]).on(sigs[0].name)
    assert pl.device == GPU
    assert pl.reason == "no NPU here → GPU"


def test_spills_to_a_remote_machine_when_allowed_and_nothing_local_fits():
    # One signal too big for any single local device, but remote-eligible: it
    # goes to the pool instead of being crammed over budget locally.
    big = Signal("big", rate=1.0, costs={NPU: 0.9, GPU: 0.9, CPU: 2.0},
                 remote=True)
    result = plan([big], available=[NPU, GPU, CPU], headroom=0.75,
                  remote=["REMOTE:gpu-01"])
    pl = result.on("big")
    assert pl.device == "REMOTE:gpu-01"
    assert "machine" in pl.reason


def test_heaviest_signal_claims_the_npu_first():
    # Placed in light→heavy order, the heavy one must still win the NPU: it is
    # placed first by weight, so the light one does not strand it on the GPU.
    light = Signal("light", rate=1.0, costs={NPU: 0.1, GPU: 0.05, CPU: 0.3})
    heavy = Signal("heavy", rate=1.0, costs={NPU: 0.7, GPU: 0.4, CPU: 1.5})
    result = plan([light, heavy], available=[NPU, GPU, CPU], headroom=0.75)
    assert result.on("heavy").device == NPU
    assert result.on("light").device == GPU      # NPU would overflow with both


def test_unrunnable_signal_is_reported_not_crashed():
    # A signal whose chain names no device this machine has is left unplaced,
    # with a reason — never silently dropped.
    odd = Signal("gpu-only", rate=1.0, costs={GPU: 0.1}, chain=(GPU,))
    result = plan([odd], available=[CPU])
    pl = result.on("gpu-only")
    assert pl.device == ""
    assert not result.fits
    assert "GPU" in pl.reason


def test_over_budget_single_device_is_placed_but_flagged():
    # No fallback left and it overflows: placed on the last candidate, flagged.
    big = Signal("big", rate=1.0, costs={CPU: 0.9})
    result = plan([big], available=[CPU], headroom=0.75)
    assert result.on("big").device == CPU
    assert result.devices[CPU].over(0.75)
    assert not result.fits

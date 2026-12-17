"""A video without sound is analysed like any other, minus what needs sound.

It used to end as "Failed" with no reason in the log: the peak step read every
RuntimeError as a cancel, and ffmpeg finding no audio track is one.
"""
from __future__ import annotations

import os
import threading

import pytest

from modules.audio.sound_track import find_peaks, has_sound

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def write_clip(path, sound):
    av = pytest.importorskip("av")
    np = pytest.importorskip("numpy")
    with av.open(str(path), "w") as out:
        video = out.add_stream("mpeg4", rate=10)
        video.width, video.height, video.pix_fmt = 64, 64, "yuv420p"
        audio = out.add_stream("aac", rate=44100) if sound else None
        for _ in range(5):
            frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), "uint8"), format="rgb24")
            out.mux(video.encode(frame))
        out.mux(video.encode())
        if audio is not None:
            frame = av.AudioFrame.from_ndarray(
                np.zeros((1, 1024), "float32"), format="fltp", layout="mono")
            frame.sample_rate = 44100
            out.mux(audio.encode(frame))
            out.mux(audio.encode())
    return path


def no_audio(video_path, cancel_flag=None):
    raise RuntimeError("ffmpeg failed: no stream")


class TestHasSound:
    @pytest.mark.parametrize("sound", [True, False])
    def test_it_reads_the_tracks(self, tmp_path, sound):
        assert has_sound(write_clip(tmp_path / "clip.mp4", sound)) is sound

    def test_a_file_it_cannot_read_is_not_called_silent(self, tmp_path):
        assert has_sound(tmp_path / "missing.mp4") is True


class TestFindPeaks:
    def test_the_peaks_come_through(self):
        assert find_peaks(lambda path, cancel_flag: [1.5, 2.0], "v.mp4", log=lambda t: None) == [1.5, 2.0]

    def test_a_failure_costs_the_peaks_not_the_video_and_is_logged(self):
        log = []
        assert find_peaks(no_audio, "v.mp4", threading.Event(), log.append) == []
        assert any("no stream" in line for line in log)

    def test_a_cancel_still_stops_the_run(self):
        flag = threading.Event()

        def cancelled_midway(path, cancel_flag):
            cancel_flag.set()
            raise RuntimeError("killed")

        with pytest.raises(RuntimeError, match="cancelled"):
            find_peaks(cancelled_midway, "v.mp4", flag, lambda t: None)

    def test_a_cancel_before_it_starts_reads_nothing(self):
        flag = threading.Event()
        flag.set()
        with pytest.raises(RuntimeError, match="cancelled"):
            find_peaks(lambda *a, **k: pytest.fail("ran"), "v.mp4", flag, lambda t: None)


def test_vocal_signals_are_not_looked_for_without_sound(tmp_path, monkeypatch):
    """They were, and the log showed a raw ffmpeg command for it."""
    from modules.audio import vocal_signals
    from modules.rules import composition_signals

    monkeypatch.setattr(vocal_signals, "analyse",
                        lambda *a, **k: pytest.fail("listened to a silent video"))
    clip, log = write_clip(tmp_path / "clip.mp4", sound=False), []
    assert composition_signals.vocal_curves(
        str(clip), cache_dir=str(tmp_path), log_fn=log.append) == {}
    assert "no sound" in log[0]


def test_the_pipeline_never_calls_the_detector_directly():
    """Both places that look for peaks, the fresh run and the cached one that
    fills in what was skipped, had the same fault."""
    with open(os.path.join(ROOT, "pipeline.py"), encoding="utf-8") as fh:
        source = fh.read()
    assert "extract_audio_peaks(" not in source
    assert source.count("find_peaks(extract_audio_peaks,") == 2

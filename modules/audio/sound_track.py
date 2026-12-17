"""Whether a video has sound, and what a run does when it has none.

A missing audio track is a fact about the file, not a failure of the run: every
other signal is still worth having. The peak step used to treat any failure to
read the sound as a cancel and returned without a word, so a silent video came
out as "Failed" with no reason anywhere, whatever else it held.
"""
from __future__ import annotations


def has_sound(video_path) -> bool:
    """False only when the file is known to hold no audio track.

    A file that cannot be opened here counts as having sound: the steps that
    read it then say what is wrong, instead of being skipped over a guess.
    Reads the container only. Nothing is decoded, so it is cheap on any file.
    """
    try:
        import av
        with av.open(str(video_path)) as container:
            return len(container.streams.audio) > 0
    except Exception as e:  # noqa: BLE001 - unknown is not silent
        print(f"[sound_track] could not read {video_path}: {type(e).__name__}: {e}")
        return True


def find_peaks(detect, video_path, cancel_flag=None, log=print) -> list:
    """``detect``'s audio peaks, or none, with the reason logged, when it fails.

    Only a cancel raises (RuntimeError, as everywhere in the pipeline).
    """
    def stop_if_cancelled():
        if cancel_flag and cancel_flag.is_set():
            log("⏹️ Cancelled during audio peak detection")
            raise RuntimeError("Operation cancelled during audio peak detection")

    stop_if_cancelled()
    try:
        peaks = detect(video_path, cancel_flag=cancel_flag)
    except Exception as e:  # noqa: BLE001 - costs this signal, not the run
        stop_if_cancelled()
        log(f"⚠️ Audio peak detection failed: {e}")
        return []
    log(f"✅ Audio peak detection done: {len(peaks)} peaks")
    return peaks

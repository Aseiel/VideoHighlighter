"""The CAPTURE lane: spans an ``npu_obs`` capture saw, one row per class.

The spans come from ``<video>_capture.json`` (:mod:`modules.capture.capture_spans`),
already in the video's time: a live capture taken while OBS recorded this
file, or a scan of it. The timeline holds one ``CaptureLane`` and asks it for
rows, bars and ◀▶ stops, as it does the SOUNDS lane.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from modules.capture import capture_spans as cs

LANE_TITLE = "CAPTURE"
MAX_ROWS = 8      # more classes than this share the last row's height


class CaptureLane:
    def __init__(self, video_path: Optional[str]):
        self.video_path = video_path or ""
        self.record: Optional[dict] = None
        self.rows: Dict[str, List[dict]] = {}
        self.reload()

    def reload(self) -> None:
        """Re-read the sidecar (after an import or a removal)."""
        try:
            self.record = cs.load(self.video_path)
        except Exception as e:  # noqa: BLE001 - a broken file is no lane
            print(f"⚠️ capture layer: spans not loaded: {e}")
            self.record = None
        self.rows = cs.rows_by_label(self.record)

    def has_spans(self) -> bool:
        return any(self.rows.values())

    def span_count(self) -> int:
        return sum(len(v) for v in self.rows.values())

    def labels(self) -> List[str]:
        return list(self.rows)

    def nav_timestamps(self) -> List[float]:
        return sorted(s["start"] for spans in self.rows.values() for s in spans)

    def summary(self) -> str:
        if not self.record:
            return ""
        kind = "live capture" if self.record.get("kind") == cs.LIVE else "scan"
        return (f"✓ {self.span_count()} spans, {len(self.rows)} classes "
                f"({kind}, {self.record.get('method', '')})")

    def draw(self, scene, y_pos: float) -> float:
        """Rows into ``scene`` (a SignalTimelineScene) from ``y_pos``; returns
        the y below the lane."""
        from video_ai_editor.timeline_bars import TimelineBar

        scene.row_labels.append((LANE_TITLE, y_pos))
        labels = self.labels()[:MAX_ROWS]
        if not labels:
            return y_pos + scene.layer_height + scene.layer_spacing
        row_height = scene.layer_height // max(1, len(labels))
        source = (self.record or {}).get("source", "")
        y = y_pos
        for label in labels:
            color = scene._query_color("capture:" + label)
            for s in self.rows[label]:
                bar = TimelineBar(
                    s["start"], max(s["end"], s["start"] + 0.25), y, row_height,
                    type(color)(color), f"{label} {s['peak']:.2f}",
                    confidence=s["peak"],
                    metadata={"type": "capture", "query": label, "peak": s["peak"],
                              "hits": s["hits"], "source": source})
                scene.draw_bar(bar)
            y += row_height
        return y_pos + scene.layer_height + scene.layer_spacing

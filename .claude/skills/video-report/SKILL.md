---
name: video-report
description: Analyse a video with VideoHighlighter's own tools and write a short report on it: what happens where, what was said, the strongest moments and why they were picked, and what the analysis could not tell. Every claim is tied to a timestamp and the signal it rests on. Use when the user asks to analyse a video, summarise it, find its best moments, or explain what is in it.
---

# Video report

The app already explains its own runs: a highlight run writes
`<output>_why.json` and `_why.html` beside its reel. This skill runs that
analysis, reads the record and writes a short report a person can check in a
click. Use the app's tools, not your own scripts: results land in the app's
cache and show in its viewer.

## Calling the tools

- If the `videohighlighter` MCP server is connected (docs/MCP.md), call its
  tools directly.
- Otherwise run the same functions with the helper, from the app's folder,
  with the Python that runs the app:
  `python .claude/skills/video-report/scripts/vh.py <tool> '<json args>'`.
  A `start_*` tool waits for its job and prints the final snapshot. Video
  paths must be absolute. Run long jobs in the background.

## Steps

1. **Look first.** `probe_video` for the length. Look for a report already
   beside the video (`*_why.json` whose `video.path` is this file). If there
   is one, reuse it. Run again only if the user asks or it lacks what the
   question needs, such as no `speech` section when the question is about
   what was said.
2. **Analyse.** `start_highlight_run` with `video_paths: [<video>]` and
   `overrides: {"use_transcript": true}`. When people's faces matter, also add
   `"face_expression_points": 1, "face_expression_labels": ["happy",
   "surprise", "sad", "anger"]`. Tell the user before a long run starts.
   Its result lists `report_json` and `report_html`.
3. **Only what the question needs.** `get_transcript` for exact quotes.
   `start_visual_search` with a short description for something the user
   names ("a red car", "people dancing"). `more_like_these` with the
   timestamps of hits the user confirmed. `get_events` for the user's own
   composition rules.
4. **Read the record.** Open `report_json` and read its keys; don't assume a
   layout. The useful ones are usually `video`, `totals`, `segments` (each
   kept moment's `start`/`end` in source seconds, `signals_present`,
   `breakdown`, `measured`, `loudest`, `motion_peak`, and `story` when
   narration ran), `near_misses`, `chapters`, `speech`,
   `expression_arc` (with `reliability`), `closing_summary` (`observed`,
   `not_established`) and `advice`.
5. **Write the report** as `<video stem>_report.html` beside the video, in the
   format below.
6. **Show it.** `show_report` with the video and the page. If it returns
   `live: false`, give the user the path: the page also appears in the
   viewer's Report tab for that video. In chat, give three to five lines: the
   overview and the strongest moment.

## The report

Plain HTML, readable in a browser. Mark every source time so the app's Report
tab can jump to it (docs/REPORT-PANEL.md):

```html
<meta name="videohighlighter-videos" content="D:\path\video.mp4">
...
<span data-vh-t="83.5">1:23</span>
```

Sections, in this order. Leave out a section that has nothing measured behind
it:

1. **Overview.** Length, what the run kept (count, total time, coverage) and
   two or three sentences on what the video contains.
2. **Timeline.** One row per chapter: time span, title or distinctive words,
   and what stands out there (loudness, motion, speech share).
3. **Strongest moments.** Each kept moment: time, why it was picked (the
   signals and their numbers, from the segment's reasons), and a quote if
   someone speaks there. Add near misses when they explain a choice.
4. **What was said.** A few short quotes with times, not the whole
   transcript.
5. **What this can't tell.** `not_established`, low `reliability` and any
   signal that never ran.
6. **Next.** The record's `advice`, rewritten as one line each.

## Rules

- Each claim names its signal and number, such as "loudest second, +9 dB over
  the median" or "motion peak at 2:14". If nothing measured it, don't claim it.
- Expressions are what the classifier **read**, never what someone felt.
- Signals give order and distance in time, never cause: "the loudest point
  comes 2 s after the motion peak", not "the crash made them shout".
- Mark source times only (`start`, `end`, `second`). The `output_*` fields
  are times inside the cut reel, on a different clock.
- Leave out the record's `thumbnail` data and its `audio` and `curves`
  arrays. They are large and add nothing a reader can check.

"""Call one of the app's MCP tool functions from a shell, and wait for its job.

For when the MCP server is not registered with the client (docs/MCP.md): the
same functions, in-process, so results and the ./cache they read are the app's.

    python .claude/skills/video-report/scripts/vh.py <tool> ['<json args>']

    vh.py probe_video '{"path": "D:/v/clip.mp4"}'
    vh.py start_highlight_run '{"video_paths": ["D:/v/clip.mp4"]}'
    vh.py get_transcript '{"video_path": "D:/v/clip.mp4"}'

A ``start_*`` tool's job is followed to the end: progress goes to stderr, the
final job snapshot (``result`` or ``error``) to stdout as JSON. Run it from the
app's folder with the Python that runs the app.
"""
from __future__ import annotations

import inspect
import json
import os
import sys
import time


def _find(name: str):
    from mcp_server import composition_tools, tools

    for module in (tools, composition_tools):
        fn = getattr(module, name, None)
        if callable(fn) and not name.startswith("_"):
            return fn
    raise SystemExit(f"No tool named {name!r} in mcp_server.tools or "
                     f"mcp_server.composition_tools.")


def _follow(tools, jobs, job_id: str) -> dict:
    last = None
    while True:
        snap = tools.get_job(jobs, job_id, log_lines=5)
        p = snap.get("progress") or {}
        line = f"{snap['status']}: {p.get('task', '')} {p.get('current', '')}/{p.get('total', '')}"
        if line != last:
            print(line, file=sys.stderr, flush=True)
            last = line
        if snap["status"] not in ("queued", "running"):
            return tools.get_job(jobs, job_id, log_lines=40)
        time.sleep(2.0)


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    app_dir = os.getcwd()
    sys.path.insert(0, app_dir)

    # The engine print()s its log; keep stdout for the one JSON result.
    result_out, sys.stdout = sys.stdout, sys.stderr

    # As mcp_server does: the engine's relative paths (./cache above all) mean
    # the app's data folder. Video paths must therefore be absolute.
    from modules.system.app_paths import user_data_dir
    try:
        os.chdir(user_data_dir())
    except OSError as e:
        print(f"could not work from {user_data_dir()}: {e}", file=sys.stderr)

    from mcp_server import tools
    from mcp_server.jobs import JobManager

    fn = _find(argv[1])
    kwargs = json.loads(argv[2]) if len(argv) > 2 else {}
    params = list(inspect.signature(fn).parameters)
    jobs = JobManager() if params and params[0] == "jobs" else None
    out = fn(jobs, **kwargs) if jobs else fn(**kwargs)
    if jobs and isinstance(out, dict) and out.get("job_id"):
        out = _follow(tools, jobs, out["job_id"])
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str),
          file=result_out, flush=True)
    return 0


if __name__ == "__main__":  # Windows spawn re-imports this file
    sys.exit(main(sys.argv))

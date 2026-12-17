"""A spawned helper must not re-run the entry script (modules/system/child_processes.py)."""
import ast
import os
import subprocess
import sys
import textwrap
import types

import multiprocessing.spawn as spawn

from modules.system.child_processes import keep_main_out_of_children

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_preparation_data_names_no_main(monkeypatch):
    fake = types.ModuleType("__main__")
    fake.__file__ = os.path.join(REPO, "main.py")
    fake.__spec__ = types.SimpleNamespace(name="main")
    monkeypatch.setitem(sys.modules, "__main__", fake)

    keep_main_out_of_children()

    data = spawn.get_preparation_data("child")
    assert "init_main_from_path" not in data
    assert "init_main_from_name" not in data


def test_spawned_child_does_not_rerun_the_script(tmp_path):
    script = tmp_path / "entry.py"
    script.write_text(textwrap.dedent(f"""
        import os, sys
        sys.path.insert(0, {REPO!r})
        print("ENTRY RAN", flush=True)
        if __name__ == "__main__":
            import multiprocessing
            from modules.system.child_processes import keep_main_out_of_children
            keep_main_out_of_children()
            p = multiprocessing.get_context("spawn").Process(target=os.getpid)
            p.start(); p.join()
            print("CHILD EXIT", p.exitcode, flush=True)
    """))
    out = subprocess.run([sys.executable, str(script)], capture_output=True,
                         text=True, timeout=60, cwd=str(tmp_path)).stdout
    assert "CHILD EXIT 0" in out
    assert out.count("ENTRY RAN") == 1


def test_main_never_reads_its_own_file_name():
    """``keep_main_out_of_children`` deletes it from ``main.py``'s module, so
    reading it there is a NameError the first time that line runs (issue #47:
    a fresh start from source crashed on the first-language question)."""
    with open(os.path.join(REPO, "main.py"), encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    reads = [node.lineno for node in ast.walk(tree)
             if isinstance(node, ast.Name) and node.id == "__file__"]
    assert reads == [], "use modules.system.app_paths.resource_path instead"

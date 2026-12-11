"""Run the scripts of blender_scripts/ in a background Blender."""
from __future__ import annotations

import json
import subprocess
import tempfile
import threading
from pathlib import Path

from . import config

_blender_lock = threading.Semaphore(2)  # at most two Blender processes at once


class BlenderError(RuntimeError):
    pass


def run(script: str, args: dict, on_log=None, timeout: float = 1800) -> dict:
    exe = config.BLENDER_EXE
    if not exe.exists():
        raise BlenderError(f"Blender introuvable : {exe}")
    script_path = config.BLENDER_SCRIPTS / script
    with tempfile.TemporaryDirectory(prefix="polyforge_bl_") as tmp:
        args = dict(args)
        args["result_path"] = str(Path(tmp) / "result.json")
        args_path = Path(tmp) / "args.json"
        args_path.write_text(json.dumps(args), encoding="utf-8")
        cmd = [str(exe), "-b", "--factory-startup", "-noaudio", "--python-exit-code", "3",
               "-P", str(script_path), "--", str(args_path)]
        with _blender_lock:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding="utf-8", errors="replace",
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            lines = []
            try:
                for line in proc.stdout:
                    line = line.rstrip()
                    lines.append(line)
                    if on_log and line and not line.startswith("Fra:"):
                        on_log(line)
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                raise BlenderError("Blender a dépassé le délai")
        result_file = Path(args["result_path"])
        if proc.returncode != 0 or not result_file.exists():
            tail = "\n".join(lines[-25:])
            raise BlenderError(f"Blender a échoué ({script}, code {proc.returncode}) :\n{tail}")
        return json.loads(result_file.read_text(encoding="utf-8"))

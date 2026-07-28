#!/usr/bin/env python3
"""Launch the skill with its isolated installed runtime."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


RUNTIME_CONFIG = (
    Path.home() / ".cache" / "generate-voice-audio" / "runtime.json"
)


def main() -> int:
    target = Path(__file__).with_name("generate_voice_audio.py").resolve()
    python = Path(sys.executable)
    if RUNTIME_CONFIG.is_file():
        try:
            document = json.loads(RUNTIME_CONFIG.read_text(encoding="utf-8"))
            configured = Path(str(document["python"])).expanduser().resolve()
            if configured.is_file():
                python = configured
            default_profile = document.get("default_profile")
            if default_profile and "GENERATE_VOICE_AUDIO_PROFILE" not in os.environ:
                os.environ["GENERATE_VOICE_AUDIO_PROFILE"] = str(default_profile)
        except (KeyError, OSError, ValueError, json.JSONDecodeError):
            pass
    if python.resolve() == Path(sys.executable).resolve():
        os.execv(str(python), [str(python), str(target), *sys.argv[1:]])
    completed = subprocess.run([str(python), str(target), *sys.argv[1:]], check=False)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())

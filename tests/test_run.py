from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "skill" / "scripts" / "run.py"

spec = importlib.util.spec_from_file_location("portable_runner", RUNNER)
portable_runner = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(portable_runner)


class PortableRunnerTests(unittest.TestCase):
    def test_same_interpreter_preserves_child_exit_code(self) -> None:
        completed = subprocess.CompletedProcess(
            args=[],
            returncode=4,
        )
        with (
            patch.object(
                portable_runner,
                "RUNTIME_CONFIG",
                ROOT / "missing-runtime.json",
            ),
            patch.object(
                portable_runner.subprocess,
                "run",
                return_value=completed,
            ) as run,
            patch.object(sys, "argv", [str(RUNNER), "models", "select"]),
        ):
            self.assertEqual(portable_runner.main(), 4)

        command = run.call_args.args[0]
        self.assertEqual(Path(command[0]).resolve(), Path(sys.executable).resolve())
        self.assertEqual(Path(command[1]).resolve(), RUNNER.with_name("model_manager.py"))

    def test_configured_fast_provider_becomes_launcher_default(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "runtime.json"
            config.write_text(
                json.dumps(
                    {
                        "python": sys.executable,
                        "features": {
                            "selected": ["fast"],
                            "fast_provider": "supertonic",
                        },
                    }
                ),
                encoding="utf-8",
            )
            completed = subprocess.CompletedProcess(args=[], returncode=0)
            with (
                patch.object(portable_runner, "RUNTIME_CONFIG", config),
                patch.object(
                    portable_runner.subprocess,
                    "run",
                    return_value=completed,
                ) as run,
                patch.object(
                    sys,
                    "argv",
                    [
                        str(RUNNER),
                        "generate",
                        "--quality",
                        "fast",
                        "--text",
                        "Hello.",
                        "--output",
                        "hello.wav",
                    ],
                ),
            ):
                self.assertEqual(portable_runner.main(), 0)

        command = run.call_args.args[0]
        self.assertEqual(command[-2:], ["--fast-provider", "supertonic"])

    def test_explicit_fast_provider_overrides_configured_default(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "runtime.json"
            config.write_text(
                json.dumps(
                    {
                        "python": sys.executable,
                        "features": {
                            "selected": ["fast"],
                            "fast_provider": "supertonic",
                        },
                    }
                ),
                encoding="utf-8",
            )
            completed = subprocess.CompletedProcess(args=[], returncode=0)
            with (
                patch.object(portable_runner, "RUNTIME_CONFIG", config),
                patch.object(
                    portable_runner.subprocess,
                    "run",
                    return_value=completed,
                ) as run,
                patch.object(
                    sys,
                    "argv",
                    [
                        str(RUNNER),
                        "generate",
                        "--quality",
                        "fast",
                        "--fast-provider",
                        "kokoro",
                        "--text",
                        "Hello.",
                        "--output",
                        "hello.wav",
                    ],
                ),
            ):
                self.assertEqual(portable_runner.main(), 0)

        command = run.call_args.args[0]
        self.assertEqual(command.count("--fast-provider"), 1)
        self.assertIn("kokoro", command)


if __name__ == "__main__":
    unittest.main()

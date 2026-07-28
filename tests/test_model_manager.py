from __future__ import annotations

import importlib.util
import hashlib
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "generate_voice_audio_model_manager",
    ROOT / "skill" / "scripts" / "model_manager.py",
)
manager = importlib.util.module_from_spec(spec)
assert spec and spec.loader
sys.modules[spec.name] = manager
spec.loader.exec_module(manager)


def write_runtime(path: Path, *, components: str = "fast") -> Path:
    runtime_python = path.parent / "python.exe"
    runtime_python.write_bytes(b"test")
    path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "python": str(runtime_python),
                "components": components,
                "installed_from": "C:/source",
                "default_profile": None,
            }
        ),
        encoding="utf-8",
    )
    return runtime_python


class RuntimeMigrationTests(unittest.TestCase):
    def test_schema_one_all_does_not_claim_voice_design(self) -> None:
        migrated = manager.migrate_runtime_config(
            {
                "schema_version": "1.0",
                "python": "C:/python.exe",
                "components": "all",
                "unrelated": {"preserved": True},
            }
        )
        self.assertEqual(migrated["schema_version"], "2.0")
        self.assertEqual(
            migrated["features"]["selected"],
            ["fast", "reference-cloning"],
        )
        self.assertEqual(migrated["features"]["fast_provider"], "auto")
        self.assertEqual(migrated["unrelated"], {"preserved": True})

    def test_read_only_plan_does_not_write_migrated_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "runtime.json"
            write_runtime(config)
            original = config.read_bytes()

            result = manager.plan_document(
                ("fast",),
                fast_provider="auto",
                config_path=config,
                model_root=root / "models",
            )

            self.assertTrue(result["read_only"])
            self.assertEqual(
                [item["key"] for item in result["models"]],
                ["fasttext-lid"],
            )
            self.assertEqual(config.read_bytes(), original)


class PlanningTests(unittest.TestCase):
    def test_schema_one_package_group_without_manifest_is_reinstalled(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "runtime.json"
            config.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "components": "fast",
                        "python": sys.executable,
                    }
                ),
                encoding="utf-8",
            )
            plan = manager.plan_document(
                ("fast",),
                fast_provider="kokoro",
                config_path=config,
                model_root=root / "models",
            )

        self.assertIn("fast-base", plan["missing_package_groups"])
        self.assertIn("fast-kokoro", plan["missing_package_groups"])

    def test_changed_package_requirements_are_reinstalled(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "runtime.json"
            config.write_text(
                json.dumps(
                    {
                        "schema_version": manager.SCHEMA_VERSION,
                        "python": sys.executable,
                        "features": {
                            "selected": ["fast"],
                            "fast_provider": "kokoro",
                        },
                        "package_groups": {
                            "fast-base": {
                                "status": "installed",
                                "requirements": list(
                                    manager.requirements_for_package_groups(
                                        ("fast-base",)
                                    )
                                ),
                            },
                            "fast-kokoro": {
                                "status": "installed",
                                "requirements": [
                                    "torch",
                                    "kokoro==0.9.4",
                                    "misaki[en]==0.9.4",
                                    "huggingface-hub",
                                ],
                            },
                        },
                        "models": {},
                    }
                ),
                encoding="utf-8",
            )
            plan = manager.plan_document(
                ("fast",),
                fast_provider="kokoro",
                config_path=config,
                model_root=root / "models",
            )

        self.assertNotIn("fast-base", plan["missing_package_groups"])
        self.assertIn("fast-kokoro", plan["missing_package_groups"])

    def test_fast_auto_defers_provider_weights(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "runtime.json"
            write_runtime(config)
            plan = manager.plan_document(
                ("fast",),
                fast_provider="auto",
                config_path=config,
                model_root=root / "models",
            )
        self.assertEqual(plan["download_count"], 1)
        self.assertEqual(
            [item["key"] for item in plan["models"]],
            ["fasttext-lid"],
        )
        self.assertNotIn("kokoro", [item["key"] for item in plan["models"]])
        self.assertNotIn("supertonic-3", [item["key"] for item in plan["models"]])
        self.assertIn("deferred", plan["notes"][0])
        self.assertEqual(plan["python_package_plan"][0]["group"], "fast-base")
        self.assertEqual(
            plan["python_package_plan"][0]["source"],
            "Python Package Index via uv",
        )
        self.assertIn(
            "fasttext-wheel==0.9.2",
            plan["python_package_plan"][0]["requirements"],
        )

    def test_plan_exposes_pinned_qwen_source_target_and_size(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "runtime.json"
            write_runtime(config, components="good")
            plan = manager.plan_document(
                ("reference-cloning", "voice-design"),
                fast_provider="auto",
                config_path=config,
                model_root=root / "models",
            )
        self.assertEqual(plan["download_count"], 2)
        base, design = plan["models"]
        self.assertEqual(base["model_id"], "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
        self.assertEqual(
            design["model_id"],
            "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        )
        self.assertEqual(len(base["revision"]), 40)
        self.assertGreater(base["approximate_bytes"], 4_000_000_000)
        self.assertTrue(base["target"].endswith("qwen3-tts-12hz-1.7b-base"))

    def test_fast_explicit_provider_plans_only_that_provider(self) -> None:
        self.assertEqual(
            [item.key for item in manager.artifacts_for(("fast",), fast_provider="kokoro")],
            ["fasttext-lid", "kokoro"],
        )
        self.assertEqual(
            [
                item.key
                for item in manager.artifacts_for(
                    ("fast",), fast_provider="supertonic"
                )
            ],
            ["fasttext-lid", "supertonic-3"],
        )


class MutationTests(unittest.TestCase):
    def test_parallel_provider_installs_merge_model_and_package_records(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime_python = root / "python.exe"
            runtime_python.write_bytes(b"test")
            config = root / "runtime.json"
            config.write_text(
                json.dumps(
                    {
                        "schema_version": "2.0",
                        "python": str(runtime_python),
                        "features": {"selected": ["fast"], "fast_provider": "auto"},
                        "package_groups": {},
                        "models": {},
                    }
                ),
                encoding="utf-8",
            )
            payload = b"fasttext"
            classifier = manager.FileArtifact(
                key="fasttext-lid",
                model_id="facebookresearch/fastText/lid.176.ftz",
                revision=f"sha256:{hashlib.sha256(payload).hexdigest()}",
                filename="lid.176.ftz",
                approximate_bytes=len(payload),
                url="https://example.invalid/lid.176.ftz",
                sha256=hashlib.sha256(payload).hexdigest(),
            )
            errors: list[BaseException] = []

            def runner(
                _python: Path,
                action: str,
                request: dict[str, object],
            ) -> dict[str, object]:
                if action == "dry-run":
                    return {"files": 3, "total_bytes": 10, "download_bytes": 10}
                destination = Path(str(request["destination"]))
                artifact = next(
                    item
                    for item in manager.ARTIFACTS.values()
                    if item.model_id == request["model_id"]
                )
                for relative in artifact.required_files:
                    path = destination / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"model")
                return {"path": str(destination)}

            def install(provider: str) -> None:
                try:
                    manager.apply_features(
                        ("fast",),
                        fast_provider=provider,
                        select=False,
                        confirm_download=True,
                        config_path=config,
                        model_root=root / "models",
                        runner=runner,
                        package_runner=lambda *_args: time.sleep(0.08),
                        file_runner=lambda _url, destination: destination.write_bytes(
                            payload
                        ),
                    )
                except BaseException as exc:  # pragma: no cover - asserted below
                    errors.append(exc)

            with patch.object(manager, "FASTTEXT_ARTIFACT", classifier):
                threads = [
                    threading.Thread(target=install, args=(provider,))
                    for provider in ("kokoro", "supertonic")
                ]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()

            document = json.loads(config.read_text(encoding="utf-8"))

        self.assertEqual(errors, [])
        self.assertEqual(
            set(document["models"]),
            {"fasttext-lid", "kokoro", "supertonic-3"},
        )
        self.assertEqual(
            set(document["package_groups"]),
            {"fast-base", "fast-kokoro", "fast-supertonic"},
        )

    def test_mutation_refuses_to_install_into_uninitialized_python(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(
                manager.ModelManagerError,
                "isolated runtime is not initialized",
            ):
                manager.apply_features(
                    ("fast",),
                    fast_provider="auto",
                    select=True,
                    confirm_download=True,
                    config_path=root / "missing-runtime.json",
                    model_root=root / "models",
                    package_runner=lambda *_args: self.fail(
                        "global Python must never be mutated"
                    ),
                    file_runner=lambda *_args: self.fail(
                        "downloads must not start before runtime initialization"
                    ),
                )

    def test_mutation_requires_explicit_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "runtime.json"
            write_runtime(config)
            with self.assertRaises(manager.ConfirmationRequired):
                manager.apply_features(
                    ("fast",),
                    fast_provider="auto",
                    select=True,
                    confirm_download=False,
                    config_path=config,
                    model_root=root / "models",
                )

    def test_ensure_uses_dry_run_then_download_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "runtime.json"
            write_runtime(config, components="good")
            calls: list[tuple[str, str]] = []
            events: list[dict[str, object]] = []

            def runner(
                _python: Path,
                action: str,
                request: dict[str, object],
            ) -> dict[str, object]:
                calls.append((action, str(request["model_id"])))
                if action == "dry-run":
                    return {"files": 3, "total_bytes": 10, "download_bytes": 10}
                destination = Path(str(request["destination"]))
                artifact = next(
                    item
                    for item in manager.ARTIFACTS.values()
                    if item.model_id == request["model_id"]
                )
                for relative in artifact.required_files:
                    file = destination / relative
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.write_bytes(b"model")
                return {"path": str(destination)}

            first = manager.apply_features(
                ("reference-cloning",),
                fast_provider="auto",
                select=False,
                confirm_download=True,
                config_path=config,
                model_root=root / "models",
                runner=runner,
                package_runner=lambda *_args: None,
                emit=events.append,
            )
            second = manager.apply_features(
                ("reference-cloning",),
                fast_provider="auto",
                select=False,
                confirm_download=True,
                config_path=config,
                model_root=root / "models",
                runner=runner,
            )

            self.assertEqual(
                [action for action, _model in calls],
                ["dry-run", "download"],
            )
            self.assertEqual(first["downloaded_models"], ["qwen-base"])
            self.assertEqual(second["reused_models"], ["qwen-base"])
            self.assertEqual(
                json.loads(config.read_text(encoding="utf-8"))["models"][
                    "qwen-base"
                ]["revision"],
                manager.ARTIFACTS["qwen-base"].revision,
            )
            self.assertEqual(
                json.loads(config.read_text(encoding="utf-8"))["models"][
                    "qwen-base"
                ]["status"],
                "installed",
            )
            self.assertEqual(
                manager.managed_model_path("qwen-base", config_path=config),
                manager.ARTIFACTS["qwen-base"].destination(root / "models"),
            )
            self.assertEqual(events[0]["event"], "package_install_started")
            self.assertIn(
                "download_planning",
                [event["event"] for event in events],
            )
            self.assertEqual(events[-1]["event"], "download_complete")

    def test_partial_failure_promotes_nothing_and_keeps_config_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "runtime.json"
            write_runtime(config, components="all")
            original = config.read_bytes()
            download_count = 0

            def runner(
                _python: Path,
                action: str,
                request: dict[str, object],
            ) -> dict[str, object]:
                nonlocal download_count
                if action == "dry-run":
                    return {"files": 3, "total_bytes": 10, "download_bytes": 10}
                download_count += 1
                if download_count == 2:
                    raise manager.ModelManagerError("injected failure")
                destination = Path(str(request["destination"]))
                artifact = next(
                    item
                    for item in manager.ARTIFACTS.values()
                    if item.model_id == request["model_id"]
                )
                for relative in artifact.required_files:
                    file = destination / relative
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.write_bytes(b"model")
                return {"path": str(destination)}

            with self.assertRaisesRegex(manager.ModelManagerError, "injected"):
                manager.apply_features(
                    ("reference-cloning", "voice-design"),
                    fast_provider="auto",
                    select=True,
                    confirm_download=True,
                    config_path=config,
                    model_root=root / "models",
                    runner=runner,
                    package_runner=lambda *_args: None,
                )

            self.assertEqual(config.read_bytes(), original)
            self.assertFalse(
                manager.ARTIFACTS["qwen-base"].destination(root / "models").exists()
            )
            self.assertFalse(
                manager.ARTIFACTS["qwen-voice-design"]
                .destination(root / "models")
                .exists()
            )
            self.assertEqual(
                list((root / "models").glob(".*.partial-*")),
                [],
            )

    def test_select_persists_exact_selection_without_deleting_old_models(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "runtime.json"
            write_runtime(config)
            payload = b"fasttext"
            artifact = manager.FileArtifact(
                key="fasttext-lid",
                model_id="facebookresearch/fastText/lid.176.ftz",
                revision=f"sha256:{hashlib.sha256(payload).hexdigest()}",
                filename="lid.176.ftz",
                approximate_bytes=len(payload),
                url="https://example.invalid/lid.176.ftz",
                sha256=hashlib.sha256(payload).hexdigest(),
            )
            with patch.object(manager, "FASTTEXT_ARTIFACT", artifact):
                result = manager.apply_features(
                    ("fast",),
                    fast_provider="auto",
                    select=True,
                    confirm_download=True,
                    config_path=config,
                    model_root=root / "models",
                    runner=lambda *_args: self.fail(
                        "fast auto must not download provider weights"
                    ),
                    package_runner=lambda *_args: None,
                    file_runner=lambda _url, destination: destination.write_bytes(
                        payload
                    ),
                )
            document = json.loads(config.read_text(encoding="utf-8"))

        self.assertEqual(result["status"], "selected")
        self.assertEqual(document["features"]["selected"], ["fast"])
        self.assertEqual(document["features"]["fast_provider"], "auto")

    def test_minimal_runtime_installs_only_required_package_group(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime_python = root / "python.exe"
            runtime_python.write_bytes(b"test")
            config = root / "runtime.json"
            config.write_text(
                json.dumps(
                    {
                        "schema_version": "2.0",
                        "python": str(runtime_python),
                        "components": None,
                        "features": {"selected": [], "fast_provider": "auto"},
                        "package_groups": {},
                        "models": {},
                    }
                ),
                encoding="utf-8",
            )
            payload = b"fasttext"
            artifact = manager.FileArtifact(
                key="fasttext-lid",
                model_id="facebookresearch/fastText/lid.176.ftz",
                revision=f"sha256:{hashlib.sha256(payload).hexdigest()}",
                filename="lid.176.ftz",
                approximate_bytes=len(payload),
                url="https://example.invalid/lid.176.ftz",
                sha256=hashlib.sha256(payload).hexdigest(),
            )
            package_calls: list[tuple[str, ...]] = []
            with patch.object(manager, "FASTTEXT_ARTIFACT", artifact):
                manager.apply_features(
                    ("fast",),
                    fast_provider="auto",
                    select=False,
                    confirm_download=True,
                    config_path=config,
                    model_root=root / "models",
                    package_runner=lambda _python, requirements: package_calls.append(
                        requirements
                    ),
                    file_runner=lambda _url, destination: destination.write_bytes(
                        payload
                    ),
                )
            document = json.loads(config.read_text(encoding="utf-8"))

        self.assertEqual(len(package_calls), 1)
        self.assertIn("fasttext-wheel==0.9.2", package_calls[0])
        self.assertNotIn("kokoro==0.9.4", package_calls[0])
        self.assertNotIn("supertonic==1.3.1", package_calls[0])
        self.assertEqual(
            document["package_groups"]["fast-base"]["status"],
            "installed",
        )

    def test_managed_fasttext_uses_plain_path_entry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            classifier = root / "lid.176.ftz"
            classifier.write_bytes(b"fasttext")
            config = root / "runtime.json"
            runtime_python = root / "python.exe"
            runtime_python.write_bytes(b"test")
            config.write_text(
                json.dumps(
                    {
                        "schema_version": "2.0",
                        "python": str(runtime_python),
                        "features": {"selected": ["fast"], "fast_provider": "auto"},
                        "models": {
                            "fasttext-lid": {
                                "path": str(classifier),
                                "status": "installed",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                manager.managed_model_path("fasttext-lid", config_path=config),
                classifier.resolve(),
            )


class CommandTests(unittest.TestCase):
    def test_main_returns_confirmation_code_without_invoking_runner(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "runtime.json"
            write_runtime(config)
            code = manager.main(
                [
                    "--runtime-config",
                    str(config),
                    "--model-root",
                    str(root / "models"),
                    "select",
                    "--features",
                    "fast",
                ],
                runner=lambda *_args: self.fail("runner must not be invoked"),
            )
        self.assertEqual(code, 4)


if __name__ == "__main__":
    unittest.main()

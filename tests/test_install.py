from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "generate_voice_audio_install",
    ROOT / "install.py",
)
installer = importlib.util.module_from_spec(spec)
assert spec and spec.loader
sys.modules[spec.name] = installer
spec.loader.exec_module(installer)


class InstallTargetTests(unittest.TestCase):
    def test_all_targets_codex_claude_and_shared_agents(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            with patch.object(installer.Path, "home", return_value=home):
                destinations = installer.targets("all")

        self.assertEqual(
            destinations,
            [
                home / ".agents" / "skills" / "generate-voice-audio",
                home / ".codex" / "skills" / "generate-voice-audio",
                home / ".claude" / "skills" / "generate-voice-audio",
            ],
        )

    def test_custom_target_requires_a_destination(self) -> None:
        with self.assertRaises(installer.InstallError):
            installer.targets("custom")

    def test_custom_target_accepts_an_exact_skill_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "skills" / "generate-voice-audio"
            self.assertEqual(
                installer.targets("custom", [str(destination)]),
                [destination.resolve()],
            )


class DefaultProfileTests(unittest.TestCase):
    def test_existing_default_profile_is_resolved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            profile = Path(directory) / "profile.json"
            profile.write_text("{}\n", encoding="utf-8")
            self.assertEqual(
                installer.resolve_default_profile(str(profile)),
                str(profile.resolve()),
            )

    def test_missing_default_profile_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            profile = Path(directory) / "missing.json"
            with self.assertRaises(installer.InstallError):
                installer.resolve_default_profile(str(profile))


class FeatureSelectionTests(unittest.TestCase):
    def test_exact_features_are_preserved(self) -> None:
        self.assertEqual(
            installer.resolve_features(
                ["fast", "voice-design"],
                None,
            ),
            ("fast", "voice-design"),
        )

    def test_legacy_good_maps_only_to_reference_cloning(self) -> None:
        self.assertEqual(
            installer.resolve_features(None, "good"),
            ("reference-cloning",),
        )

    def test_features_and_legacy_components_are_mutually_exclusive(self) -> None:
        with self.assertRaises(installer.InstallError):
            installer.resolve_features(["fast"], "all")

    def test_fast_auto_omits_both_provider_packages(self) -> None:
        packages = installer.packages_for(("fast",), fast_provider="auto")
        self.assertIn("fasttext-wheel==0.9.2", packages)
        self.assertNotIn("kokoro==0.9.4", packages)
        self.assertNotIn("supertonic==1.3.1", packages)

    def test_kokoro_packages_cover_advertised_japanese_and_chinese_frontends(
        self,
    ) -> None:
        packages = installer.packages_for(("fast",), fast_provider="kokoro")
        self.assertIn("misaki[en,ja,zh]==0.9.4", packages)

    def test_reference_cloning_does_not_install_voice_design_weights(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "runtime.json"
            plan = installer.model_manager.plan_document(
                ("reference-cloning",),
                fast_provider="auto",
                config_path=config,
                model_root=root / "models",
            )
        self.assertEqual(
            [item["key"] for item in plan["models"]],
            ["qwen-base"],
        )

    def test_voice_design_does_not_install_base_weights(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = installer.model_manager.plan_document(
                ("voice-design",),
                fast_provider="auto",
                config_path=root / "runtime.json",
                model_root=root / "models",
            )
        self.assertEqual(
            [item["key"] for item in plan["models"]],
            ["qwen-voice-design"],
        )


class RuntimeTransactionTests(unittest.TestCase):
    def test_plan_discloses_possible_uv_python_download(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = root / "venv" / "Scripts" / "python.exe"
            with (
                patch.object(installer, "RUNTIME_CONFIG", root / "runtime.json"),
                patch.object(installer, "MODEL_ROOT", root / "models"),
            ):
                plan = installer.installation_plan(
                    ("fast",),
                    fast_provider="auto",
                    runtime_target=runtime,
                    runtime_managed_by_uv=True,
                )

        self.assertEqual(plan["python_runtime"]["action"], "create")
        self.assertTrue(plan["python_runtime"]["possible_network_download"])
        self.assertIn("uv may download", plan["python_runtime"]["source"])

    def test_plan_marks_package_groups_missing_for_a_different_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "runtime.json"
            old_python = root / "old-python.exe"
            new_python = root / "new-python.exe"
            old_python.write_bytes(b"old")
            config.write_text(
                json.dumps(
                    {
                        "schema_version": "2.0",
                        "python": str(old_python),
                        "features": {
                            "selected": ["fast"],
                            "fast_provider": "auto",
                        },
                        "package_groups": {
                            "fast-base": {"status": "installed"}
                        },
                        "models": {},
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch.object(installer, "RUNTIME_CONFIG", config),
                patch.object(installer, "MODEL_ROOT", root / "models"),
            ):
                plan = installer.installation_plan(
                    ("fast",),
                    fast_provider="auto",
                    runtime_target=new_python,
                )

        package_group = plan["python_package_groups"][0]
        self.assertEqual(package_group["action"], "install")
        self.assertEqual(package_group["target"], str(new_python))

    def test_changing_python_clears_interpreter_specific_package_records(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "runtime.json"
            old_python = root / "old-python.exe"
            new_python = root / "new-python.exe"
            old_python.write_bytes(b"old")
            new_python.write_bytes(b"new")
            config.write_text(
                json.dumps(
                    {
                        "schema_version": "2.0",
                        "python": str(old_python),
                        "features": {
                            "selected": ["fast"],
                            "fast_provider": "auto",
                        },
                        "package_groups": {
                            "fast-base": {"status": "installed"}
                        },
                        "models": {},
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch.object(installer, "RUNTIME_ROOT", root),
                patch.object(installer, "RUNTIME_CONFIG", config),
            ):
                installer.write_runtime_config(
                    new_python,
                    ("reference-cloning",),
                    "auto",
                    None,
                    activate=False,
                )
            document = json.loads(config.read_text(encoding="utf-8"))

        self.assertEqual(document["package_groups"], {})
        self.assertEqual(document["features"]["selected"], ["fast"])

    def test_failed_install_restores_the_previous_runtime_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "runtime.json"
            model_root = root / "models"
            python = root / "python.exe"
            destination = root / "installed-skill"
            python.write_bytes(b"runtime")
            original = json.dumps(
                {
                    "schema_version": "2.0",
                    "python": str(python),
                    "features": {
                        "selected": ["fast"],
                        "fast_provider": "auto",
                    },
                    "package_groups": {
                        "fast-base": {"status": "installed"}
                    },
                    "models": {},
                },
                indent=2,
            ).encode("utf-8")
            config.write_bytes(original)
            arguments = argparse.Namespace(
                features=["reference-cloning"],
                components=None,
                fast_provider="auto",
                plan=False,
                confirm_download=True,
                target="custom",
                skill_dir=[str(destination)],
                runtime_dir=str(root / "venv"),
                use_existing_python=str(python),
                skip_dependencies=False,
                default_profile=None,
            )
            with (
                patch.object(installer, "RUNTIME_ROOT", root),
                patch.object(installer, "RUNTIME_CONFIG", config),
                patch.object(installer, "MODEL_ROOT", model_root),
                patch.object(installer, "parse_args", return_value=arguments),
                patch.object(
                    installer.model_manager,
                    "apply_features",
                    side_effect=installer.model_manager.ModelManagerError(
                        "injected download failure"
                    ),
                ),
            ):
                with self.assertRaisesRegex(
                    installer.model_manager.ModelManagerError,
                    "injected download failure",
                ):
                    installer.main()

            self.assertEqual(config.read_bytes(), original)
            self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import importlib.util
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skill" / "scripts"

spec = importlib.util.spec_from_file_location("fast_tts", SCRIPTS / "fast_tts.py")
fast_tts = importlib.util.module_from_spec(spec)
assert spec and spec.loader
sys.modules[spec.name] = fast_tts
spec.loader.exec_module(fast_tts)


class FastRoutingTests(unittest.TestCase):
    def test_auto_routes_english_to_kokoro(self) -> None:
        self.assertEqual(fast_tts.choose_fast_provider("en", "auto"), "kokoro")

    def test_auto_routes_german_to_supertonic(self) -> None:
        self.assertEqual(
            fast_tts.choose_fast_provider("de", "auto"),
            "supertonic",
        )

    def test_unsupported_forced_kokoro_falls_back(self) -> None:
        self.assertEqual(
            fast_tts.choose_fast_provider("de", "kokoro"),
            "supertonic",
        )

    def test_explicit_supertonic_stays_supertonic(self) -> None:
        self.assertEqual(
            fast_tts.choose_fast_provider("en", "supertonic"),
            "supertonic",
        )

    def test_unknown_provider_is_rejected(self) -> None:
        with self.assertRaises(fast_tts.FastTTSError):
            fast_tts.choose_fast_provider("en", "unknown")

    def test_kokoro_cuda_failure_retries_on_cpu(self) -> None:
        provider = fast_tts.KokoroProvider(
            hardware="auto",
            voice="auto",
            model_path="managed-kokoro",
        )
        provider.active_device = "cuda"
        provider._pipelines[("en", "cuda")] = object()
        expected = fast_tts.FastAudio(b"\0\0", 24000, 1 / 24000, "hash")
        with patch.object(
            provider,
            "_generate_once",
            side_effect=[RuntimeError("CUDA failed"), expected],
        ):
            observed = provider.generate("Hello.", "en")
        self.assertIs(observed, expected)
        self.assertEqual(provider.active_device, "cpu")

    def test_supertonic_cuda_failure_retries_on_cpu(self) -> None:
        provider = fast_tts.SupertonicProvider(
            hardware="auto",
            voice="M1",
            voice_style_path=None,
            model_path="managed-supertonic",
            steps=8,
            speed=1.05,
        )
        provider.active_device = "cuda"
        provider._tts = object()
        expected = fast_tts.FastAudio(b"\0\0", 24000, 1 / 24000, "hash")

        def load_cpu(device: str) -> None:
            self.assertEqual(device, "cpu")
            provider.active_device = "cpu"
            provider._tts = object()

        with (
            patch.object(
                provider,
                "_generate_once",
                side_effect=[RuntimeError("CUDA failed"), expected],
            ),
            patch.object(provider, "_load_for_device", side_effect=load_cpu),
        ):
            observed = provider.generate("Hello.", "en")
        self.assertIs(observed, expected)
        self.assertEqual(provider.active_device, "cpu")

    def test_kokoro_refuses_implicit_download_without_managed_snapshot(self) -> None:
        provider = fast_tts.KokoroProvider(
            hardware="cpu",
            voice="auto",
            model_path=None,
        )
        with self.assertRaisesRegex(
            fast_tts.FastTTSError,
            "no managed local snapshot",
        ):
            provider._pipeline("en", "cpu")

    def test_supertonic_refuses_implicit_download_without_managed_snapshot(self) -> None:
        provider = fast_tts.SupertonicProvider(
            hardware="cpu",
            voice="M1",
            voice_style_path=None,
            model_path=None,
            steps=8,
            speed=1.05,
        )
        with self.assertRaisesRegex(
            fast_tts.FastTTSError,
            "no managed local snapshot",
        ):
            provider._load_for_device("cpu")

    def test_kokoro_uses_only_local_model_and_voice_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "voices").mkdir()
            (root / "config.json").write_text("{}", encoding="utf-8")
            (root / "kokoro-v1_0.pth").write_bytes(b"weights")
            (root / "voices" / "af_heart.pt").write_bytes(b"voice")
            captured: dict[str, object] = {}

            class FakeModel:
                def __init__(self, **kwargs: object) -> None:
                    captured["model"] = kwargs

                def to(self, device: str) -> "FakeModel":
                    captured["device"] = device
                    return self

                def eval(self) -> "FakeModel":
                    return self

            class FakePipeline:
                def __init__(self, **kwargs: object) -> None:
                    captured["pipeline"] = kwargs
                    self.model = kwargs["model"]

            module = types.ModuleType("kokoro")
            module.KModel = FakeModel
            module.KPipeline = FakePipeline
            provider = fast_tts.KokoroProvider(
                hardware="cpu",
                voice="auto",
                model_path=str(root),
            )
            with patch.dict(sys.modules, {"kokoro": module}):
                provider._pipeline("en", "cpu")

        model = captured["model"]
        self.assertEqual(model["config"], str(root / "config.json"))
        self.assertEqual(model["model"], str(root / "kokoro-v1_0.pth"))

    def test_supertonic_disables_upstream_auto_download(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text("{}", encoding="utf-8")
            captured: dict[str, object] = {}

            class FakeTTS:
                def __init__(self, **kwargs: object) -> None:
                    captured.update(kwargs)
                    self.model = types.SimpleNamespace(
                        dp_ort=object(),
                        text_enc_ort=object(),
                        vector_est_ort=object(),
                        vocoder_ort=object(),
                    )

                def get_voice_style(self, voice: str) -> object:
                    return voice

            supertonic = types.ModuleType("supertonic")
            supertonic.TTS = FakeTTS
            loader = types.ModuleType("supertonic.loader")
            loader.DEFAULT_ONNX_PROVIDERS = []
            onnxruntime = types.ModuleType("onnxruntime")
            onnxruntime.get_available_providers = lambda: ["CPUExecutionProvider"]
            provider = fast_tts.SupertonicProvider(
                hardware="cpu",
                voice="M1",
                voice_style_path=None,
                model_path=str(root),
                steps=8,
                speed=1.05,
            )
            with patch.dict(
                sys.modules,
                {
                    "onnxruntime": onnxruntime,
                    "supertonic": supertonic,
                    "supertonic.loader": loader,
                },
            ):
                provider._load_for_device("cpu")

        self.assertEqual(captured["model"], "supertonic-3")
        self.assertEqual(captured["model_dir"], str(root.resolve()))
        self.assertFalse(captured["auto_download"])


class AudioTests(unittest.TestCase):
    def test_canonical_audio_is_mono_pcm16_24khz(self) -> None:
        import numpy as np

        waveform = np.linspace(-0.5, 0.5, 4410, dtype=np.float32)
        audio = fast_tts._canonical_audio(waveform, 44100)
        self.assertEqual(audio.sample_rate, 24000)
        self.assertGreater(audio.duration_seconds, 0.09)
        self.assertLess(audio.duration_seconds, 0.11)
        self.assertEqual(len(audio.pcm16) % 2, 0)

    def test_write_pcm16_wav_has_exact_clock(self) -> None:
        pcm = b"\0\0" * 2400
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "part.wav"
            fast_tts._write_pcm16_wav(path, pcm, 24000)
            with wave.open(str(path), "rb") as source:
                self.assertEqual(source.getnchannels(), 1)
                self.assertEqual(source.getsampwidth(), 2)
                self.assertEqual(source.getframerate(), 24000)
                self.assertEqual(source.getnframes(), 2400)


if __name__ == "__main__":
    unittest.main()

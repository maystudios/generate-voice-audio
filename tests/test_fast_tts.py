from __future__ import annotations

import importlib.util
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skill" / "scripts"

spec = importlib.util.spec_from_file_location("fast_tts", SCRIPTS / "fast_tts.py")
fast_tts = importlib.util.module_from_spec(spec)
assert spec and spec.loader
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
        provider = fast_tts.KokoroProvider(hardware="auto", voice="auto")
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

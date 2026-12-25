"""Speech-to-text (serve/stt.py): multipart parsing, WAV conversion, and transcription through a fake
whisper-cli (the real binary is CPU-only by build; here a script stands in and records its argv).

    python -m unittest tests.test_stt -v     (from the repo root)
"""
import io
import json
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import stt


def make_wav(rate=8000, channels=1, sampwidth=2, seconds=0.5):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sampwidth)
        w.setframerate(rate)
        frame = b"\x00" * sampwidth * channels
        w.writeframes(frame * int(rate * seconds))
    return buf.getvalue()


class MultipartTest(unittest.TestCase):
    def test_fields_and_file(self):
        body = (
            b"------t\r\n"
            b'Content-Disposition: form-data; name="model"\r\n\r\n'
            b"whisper-large-v3-turbo\r\n"
            b"------t\r\n"
            b'Content-Disposition: form-data; name="file"; filename="voice.wav"\r\n'
            b"Content-Type: audio/wav\r\n\r\n"
            b"RIFF....WAVEfmt \r\n\x00\x01\r\n"
            b"------t--\r\n"
        )
        fields, files = stt.parse_multipart(body, "multipart/form-data; boundary=----t")
        self.assertEqual(fields["model"], "whisper-large-v3-turbo")
        self.assertEqual(files["file"][0], "voice.wav")
        self.assertEqual(files["file"][1], b"RIFF....WAVEfmt \r\n\x00\x01")

    def test_missing_boundary_refused(self):
        with self.assertRaises(ValueError):
            stt.parse_multipart(b"x", "multipart/form-data")


class WavConvertTest(unittest.TestCase):
    def test_stereo_22050_becomes_mono_16k(self):
        out, dur = stt.wav_to_16k_mono(make_wav(rate=22050, channels=2))
        with wave.open(io.BytesIO(out)) as w:
            self.assertEqual((w.getnchannels(), w.getsampwidth(), w.getframerate()), (1, 2, 16000))
        self.assertAlmostEqual(dur, 0.5, places=1)

    def test_8bit_and_16k_passthrough_shape(self):
        out, dur = stt.wav_to_16k_mono(make_wav(rate=16000, channels=1, sampwidth=1))
        with wave.open(io.BytesIO(out)) as w:
            self.assertEqual((w.getnchannels(), w.getsampwidth(), w.getframerate()), (1, 2, 16000))
        self.assertAlmostEqual(dur, 0.5, places=1)

    def test_non_wav_refused(self):
        with self.assertRaises(ValueError):
            stt.wav_to_16k_mono(b"this is not audio")


FAKE_CLI = r'''
import json, sys
argv = sys.argv[1:]
prefix = argv[argv.index("-of") + 1]
with open(prefix + ".argv.json", "w") as f:
    json.dump(argv, f)
with open(prefix + ".json", "w") as f:
    json.dump({"result": {"language": "en"}, "transcription": [{"text": " hello "}, {"text": "world"}]}, f)
'''


class ModelPathTest(unittest.TestCase):
    def test_falls_back_to_whichever_model_is_downloaded(self):
        # (the mic prompt downloads q5_0; a request naming the full model must still find it)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "ggml-large-v3-turbo-q5_0.bin").write_bytes(b"x")
            with mock.patch.object(stt, "model_dir", return_value=Path(d)), \
                    mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("MNTQ_WHISPER_MODEL", None)
                p, name = stt.model_path("whisper-large-v3-turbo")
                self.assertEqual(name, "large-v3-turbo-q5_0")
                self.assertTrue(p.is_file())
                self.assertTrue(stt.status()["ready"] or stt.cli_path() is None)


class TranscribeTest(unittest.TestCase):
    def test_fake_cli_end_to_end_and_cleanup(self):
        with tempfile.TemporaryDirectory() as d:
            cli = Path(d) / "fake_whisper.py"
            cli.write_text(FAKE_CLI, encoding="utf-8")
            model = Path(d) / "ggml-dummy.bin"
            model.write_bytes(b"dummy")
            before = set(Path(tempfile.gettempdir()).glob("mntq-stt-*"))
            env = {"MNTQ_WHISPER_CLI": str(cli), "MNTQ_WHISPER_MODEL": str(model)}
            with mock.patch.dict(os.environ, env):
                out = stt.transcribe(make_wav(rate=8000), model=None, language="en")
            self.assertEqual(out["text"], "hello world")
            self.assertEqual(out["language"], "en")
            self.assertAlmostEqual(out["duration"], 0.5, places=1)
            after = set(Path(tempfile.gettempdir()).glob("mntq-stt-*"))
            self.assertEqual(before, after)              # (temp audio and output are gone)

    def test_missing_cli_and_model_are_named(self):
        with mock.patch.dict(os.environ, {"MNTQ_WHISPER_CLI": "/nonexistent/whisper-cli"}):
            with self.assertRaises(FileNotFoundError):
                stt.transcribe(make_wav())
        with tempfile.TemporaryDirectory() as d:
            cli = Path(d) / "fake_whisper.py"
            cli.write_text(FAKE_CLI, encoding="utf-8")
            env = {"MNTQ_WHISPER_CLI": str(cli)}
            with mock.patch.dict(os.environ, env, clear=False):
                os.environ.pop("MNTQ_WHISPER_MODEL", None)
                with mock.patch.object(stt, "model_dir", return_value=Path(d)):
                    with self.assertRaises(FileNotFoundError):
                        stt.transcribe(make_wav())


if __name__ == "__main__":
    unittest.main()

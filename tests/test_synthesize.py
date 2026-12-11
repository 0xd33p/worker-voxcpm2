import importlib.util
import os
import sys
import types

import pytest


def load_synthesize(monkeypatch):
    boto3_module = types.ModuleType("boto3")
    botocore_module = types.ModuleType("botocore")
    botocore_config_module = types.ModuleType("botocore.config")
    botocore_config_module.Config = lambda **kwargs: kwargs
    botocore_module.config = botocore_config_module
    requests_module = types.ModuleType("requests")
    requests_module.request = lambda *args, **kwargs: None

    monkeypatch.setitem(sys.modules, "boto3", boto3_module)
    monkeypatch.setitem(sys.modules, "botocore", botocore_module)
    monkeypatch.setitem(sys.modules, "botocore.config", botocore_config_module)
    monkeypatch.setitem(sys.modules, "requests", requests_module)

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "synthesize.py")
    spec = importlib.util.spec_from_file_location("synthesize_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prompt_audio_without_prompt_text_is_rejected(monkeypatch):
    synthesize = load_synthesize(monkeypatch)

    with pytest.raises(SystemExit):
        synthesize.parse_args(["--text", "hi", "--prompt-audio", "prompt.wav"])


def test_timeout_at_presign_expiry_is_rejected(monkeypatch):
    synthesize = load_synthesize(monkeypatch)

    with pytest.raises(SystemExit):
        synthesize.parse_args(["--text", "hi", "--timeout", "1800"])


def test_resolve_text_reads_file_and_checks_length(monkeypatch, tmp_path):
    synthesize = load_synthesize(monkeypatch)
    text_file = tmp_path / "text.txt"
    text_file.write_text("  Xin chao tu file.  \n", encoding="utf-8")

    args = synthesize.parse_args(["--text-file", str(text_file)])

    assert synthesize.resolve_text(args) == "Xin chao tu file."

    long_args = synthesize.parse_args(["--text", "a" * (synthesize.MAX_TEXT_CHARS + 1)])
    with pytest.raises(SystemExit, match="too long"):
        synthesize.resolve_text(long_args)


def test_validate_audio_file_rejects_bad_suffix_and_missing(monkeypatch, tmp_path):
    synthesize = load_synthesize(monkeypatch)
    bad_suffix = tmp_path / "notes.txt"
    bad_suffix.write_bytes(b"hello")

    with pytest.raises(SystemExit, match="unsupported file type"):
        synthesize.validate_audio_file(bad_suffix)

    with pytest.raises(SystemExit, match="file not found"):
        synthesize.validate_audio_file(tmp_path / "missing.wav")

    good = tmp_path / "ref.wav"
    good.write_bytes(b"RIFF")
    assert synthesize.validate_audio_file(good) == good.resolve()


def test_validate_audio_file_rejects_oversized(monkeypatch, tmp_path):
    synthesize = load_synthesize(monkeypatch)
    big = tmp_path / "big.wav"
    big.write_bytes(b"xyz")
    monkeypatch.setattr(synthesize, "MAX_AUDIO_BYTES", 2)

    with pytest.raises(SystemExit, match="file too large"):
        synthesize.validate_audio_file(big)


def test_build_input_includes_prompt_only_with_audio(monkeypatch):
    synthesize = load_synthesize(monkeypatch)
    args = synthesize.parse_args(
        [
            "--text",
            "hi",
            "--prompt-audio",
            "prompt.wav",
            "--prompt-text",
            "Ban ghi.",
            "--seed",
            "3",
        ]
    )

    payload = synthesize.build_input(
        args,
        "hi",
        "https://example.com/ref.wav",
        "https://example.com/prompt.wav",
        "https://example.com/out.wav?sig=1",
    )

    assert payload["reference_audio"] == "https://example.com/ref.wav"
    assert payload["prompt_audio"] == "https://example.com/prompt.wav"
    assert payload["prompt_text"] == "Ban ghi."
    assert payload["seed"] == 3
    assert payload["output_upload_url"].endswith("sig=1")


def test_delete_quietly_swallows_client_errors(monkeypatch):
    synthesize = load_synthesize(monkeypatch)

    class FailingClient:
        def delete_object(self, **kwargs):
            raise RuntimeError("r2 unavailable")

    synthesize.delete_quietly(FailingClient(), "bucket", "some/key.wav")

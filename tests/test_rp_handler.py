import os
import sys
import types

import pytest


class LineTimer:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeDebugUtils:
    LineTimer = LineTimer

    @staticmethod
    def FunctionTimer(func):
        return func


class FakeResponse:
    def raise_for_status(self):
        pass


def install_fake_modules(records):
    runpod_module = types.ModuleType("runpod")
    serverless_module = types.ModuleType("runpod.serverless")
    utils_module = types.ModuleType("runpod.serverless.utils")
    validator_module = types.ModuleType("runpod.serverless.utils.rp_validator")

    def fake_validate(job_input, schema):
        validated = {name: spec.get("default") for name, spec in schema.items()}
        errors = []
        for name, spec in schema.items():
            if name not in job_input or job_input[name] is None:
                if spec.get("required"):
                    errors.append(f"{name} is required")
                continue
            value = job_input[name]
            expected = spec["type"]
            if expected is bool:
                type_ok = type(value) is bool
            elif expected is int:
                type_ok = type(value) is int
            elif expected is float:
                type_ok = isinstance(value, (int, float)) and not isinstance(value, bool)
            else:
                type_ok = isinstance(value, expected)
            if not type_ok:
                errors.append(f"{name} must be {expected.__name__}")
        if errors:
            return {"errors": errors}
        validated.update(job_input)
        return {"validated_input": validated}

    def fake_download(job_id, urls):
        records["downloads"].append((job_id, list(urls)))
        if records.get("download_none"):
            return [None]
        path = "/tmp/downloaded/" + os.path.basename(urls[0])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(b"downloaded-audio")
        return [path]

    cleanup_module = types.SimpleNamespace(
        clean=lambda paths: records["cleanups"].append(list(paths))
    )

    validator_module.validate = fake_validate
    utils_module.download_files_from_urls = fake_download
    utils_module.rp_cleanup = cleanup_module
    utils_module.rp_debugger = FakeDebugUtils
    serverless_module.utils = utils_module
    runpod_module.serverless = serverless_module

    soundfile_module = types.ModuleType("soundfile")

    def fake_write(path, data, sample_rate):
        records["writes"].append((path, list(data), sample_rate))
        with open(path, "wb") as handle:
            handle.write(b"fake-wav-bytes")

    soundfile_module.write = fake_write

    requests_module = types.ModuleType("requests")

    def fake_put(url, data=None, headers=None, timeout=None):
        payload = data.read() if data is not None else b""
        records["puts"].append(
            {"url": url, "payload": payload, "headers": headers, "timeout": timeout}
        )
        if records.get("fail_put"):
            raise RuntimeError("put failed")
        return FakeResponse()

    requests_module.put = fake_put

    sys.modules["runpod"] = runpod_module
    sys.modules["runpod.serverless"] = serverless_module
    sys.modules["runpod.serverless.utils"] = utils_module
    sys.modules["runpod.serverless.utils.rp_validator"] = validator_module
    sys.modules["soundfile"] = soundfile_module
    sys.modules["requests"] = requests_module


class FakeTTSModel:
    sample_rate = 48000


class FakeVoxCPM:
    def __init__(self):
        self.tts_model = FakeTTSModel()
        self.calls = []
        self.file_bytes = {}

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        for key in ("reference_wav_path", "prompt_wav_path"):
            if key in kwargs and os.path.exists(kwargs[key]):
                with open(kwargs[key], "rb") as handle:
                    self.file_bytes[key] = handle.read()
        return [0.0] * 48000


@pytest.fixture()
def handler(monkeypatch):
    records = {"downloads": [], "cleanups": [], "writes": [], "puts": []}
    stubbed = [
        "runpod",
        "runpod.serverless",
        "runpod.serverless.utils",
        "runpod.serverless.utils.rp_validator",
        "soundfile",
        "requests",
    ]
    saved = {name: sys.modules.get(name) for name in stubbed}
    install_fake_modules(records)
    for name in ["rp_handler", "predict", "rp_schema"]:
        sys.modules.pop(name, None)

    # rp_handler calls MODEL.setup() at import, which loads the model eagerly.
    fake_model = FakeVoxCPM()
    fake_voxcpm = types.ModuleType("voxcpm")
    fake_voxcpm.VoxCPM = types.SimpleNamespace(
        from_pretrained=lambda *args, **kwargs: fake_model
    )
    monkeypatch.setitem(sys.modules, "voxcpm", fake_voxcpm)

    import rp_handler

    assert rp_handler.MODEL.model is fake_model
    yield rp_handler, fake_model, records
    sys.modules.pop("rp_handler", None)
    for name, module in saved.items():
        if module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module


def make_job(**input_overrides):
    job_input = {
        "text": "Xin chao, day la mot cau thu nghiem.",
        "output_upload_url": "https://bucket.example/results/out.wav?signature=abc",
    }
    job_input.update(input_overrides)
    return {"id": "job-123", "input": job_input}


def test_plain_tts_uploads_wav_and_returns_metadata(handler):
    rp_handler, fake_model, records = handler

    result = rp_handler.run_voxcpm_job(
        make_job(cfg_value=1.5, inference_timesteps=20, normalize=True, retry_badcase=False)
    )

    assert result == {
        "model": "openbmb/VoxCPM2",
        "format": "wav",
        "sample_rate": 48000,
        "duration_sec": 1.0,
        "size_bytes": len(b"fake-wav-bytes"),
    }
    assert len(records["puts"]) == 1
    assert records["puts"][0]["url"].endswith("signature=abc")
    assert records["puts"][0]["headers"] == {"Content-Type": "audio/wav"}
    assert records["puts"][0]["payload"] == b"fake-wav-bytes"
    assert fake_model.calls[0]["text"] == "Xin chao, day la mot cau thu nghiem."
    assert fake_model.calls[0]["cfg_value"] == 1.5
    assert fake_model.calls[0]["inference_timesteps"] == 20
    assert fake_model.calls[0]["normalize"] is True
    assert fake_model.calls[0]["retry_badcase"] is False
    assert "reference_wav_path" not in fake_model.calls[0]
    assert "prompt_wav_path" not in fake_model.calls[0]
    assert "prompt_text" not in fake_model.calls[0]
    assert len(records["writes"]) == 1
    assert records["writes"][0][1] == [0.0] * 48000
    assert records["writes"][0][2] == 48000
    assert records["cleanups"] == [["input_objects"]]


def test_hifi_cloning_downloads_reference_and_prompt(handler):
    rp_handler, fake_model, records = handler

    result = rp_handler.run_voxcpm_job(
        make_job(
            reference_audio="https://cdn.example/ref.wav",
            prompt_audio="https://cdn.example/prompt.wav",
            prompt_text="Ban ghi giong mau.",
        )
    )

    assert "error" not in result
    assert records["downloads"] == [
        ("job-123", ["https://cdn.example/ref.wav"]),
        ("job-123", ["https://cdn.example/prompt.wav"]),
    ]
    call = fake_model.calls[0]
    assert call["reference_wav_path"] == "/tmp/downloaded/ref.wav"
    assert call["prompt_wav_path"] == "/tmp/downloaded/prompt.wav"
    assert call["prompt_text"] == "Ban ghi giong mau."
    assert fake_model.file_bytes["reference_wav_path"] == b"downloaded-audio"
    assert not os.path.exists("/tmp/downloaded/ref.wav")
    assert not os.path.exists("/tmp/downloaded/prompt.wav")


def test_prompt_without_text_fails_before_generation_and_upload(handler):
    rp_handler, fake_model, records = handler

    result = rp_handler.run_voxcpm_job(
        make_job(prompt_audio="https://cdn.example/prompt.wav")
    )

    assert "prompt_text is required" in result["error"]
    assert fake_model.calls == []
    assert records["puts"] == []


def test_both_reference_sources_fail_before_generation(handler):
    rp_handler, fake_model, records = handler

    result = rp_handler.run_voxcpm_job(
        make_job(
            reference_audio="https://cdn.example/ref.wav",
            reference_audio_base64="UklGRg==",
        )
    )

    assert "reference_audio" in result["error"]
    assert fake_model.calls == []
    assert records["puts"] == []


def test_base64_reference_and_prompt_are_decoded_to_tempfiles(handler):
    import base64

    rp_handler, fake_model, records = handler
    reference_bytes = b"RIFF-reference-bytes"
    prompt_bytes = b"RIFF-prompt-bytes"

    result = rp_handler.run_voxcpm_job(
        make_job(
            reference_audio_base64=base64.b64encode(reference_bytes).decode(),
            prompt_audio_base64=base64.b64encode(prompt_bytes).decode(),
            prompt_text="Ban ghi giong mau.",
        )
    )

    assert "error" not in result
    assert records["downloads"] == []
    assert fake_model.file_bytes["reference_wav_path"] == reference_bytes
    assert fake_model.file_bytes["prompt_wav_path"] == prompt_bytes


def test_missing_output_upload_url_returns_inline_base64(handler):
    import base64

    rp_handler, fake_model, records = handler
    job = make_job()
    del job["input"]["output_upload_url"]

    result = rp_handler.run_voxcpm_job(job)

    assert result["audio_base64"] == base64.b64encode(b"fake-wav-bytes").decode()
    assert result["format"] == "wav"
    assert result["sample_rate"] == 48000
    assert records["puts"] == []


def test_oversized_inline_result_without_upload_url_is_an_error(handler, monkeypatch):
    rp_handler, fake_model, records = handler
    monkeypatch.setattr(rp_handler, "MAX_INLINE_BASE64_BYTES", 4)
    job = make_job()
    del job["input"]["output_upload_url"]

    result = rp_handler.run_voxcpm_job(job)

    assert "provide output_upload_url" in result["error"]
    assert "audio_base64" not in result
    assert records["puts"] == []


def test_wrong_type_fails_validation(handler):
    rp_handler, fake_model, records = handler

    result = rp_handler.run_voxcpm_job(make_job(cfg_value="high"))

    assert "cfg_value must be float" in str(result["error"])
    assert fake_model.calls == []
    assert records["puts"] == []


def test_seed_is_forwarded_to_predictor(handler, monkeypatch):
    rp_handler, fake_model, records = handler
    applied = []
    monkeypatch.setattr(rp_handler.predict, "apply_seed", applied.append)

    result = rp_handler.run_voxcpm_job(make_job(seed=42))

    assert "error" not in result
    assert applied == [42]


def test_failed_reference_download_is_an_error_not_silent_plain_tts(handler):
    rp_handler, fake_model, records = handler
    records["download_none"] = True

    result = rp_handler.run_voxcpm_job(
        make_job(reference_audio="https://cdn.example/ref.wav")
    )

    assert "failed to download reference_audio" in result["error"]
    assert fake_model.calls == []
    assert records["puts"] == []


def test_invalid_base64_is_an_error_before_generation(handler):
    rp_handler, fake_model, records = handler

    result = rp_handler.run_voxcpm_job(
        make_job(reference_audio_base64="not-base64!!!")
    )

    assert "error" in result
    assert fake_model.calls == []
    assert records["puts"] == []


def test_rp_handler_as_main_starts_serverless(handler):
    import runpy

    rp_handler, fake_model, records = handler
    started = []
    sys.modules["runpod.serverless"].start = started.append

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "rp_handler.py")
    runpy.run_path(path, run_name="__main__")

    assert len(started) == 1
    assert callable(started[0]["handler"])


def test_upload_failure_propagates_and_still_cleans_up(handler):
    rp_handler, fake_model, records = handler
    records["fail_put"] = True

    with pytest.raises(RuntimeError, match="put failed"):
        rp_handler.run_voxcpm_job(make_job())

    assert records["cleanups"] == [["input_objects"]]
    assert not os.path.exists(records["writes"][0][0])

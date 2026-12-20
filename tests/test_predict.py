import sys
import types

import pytest

import predict
from predict import MAX_TEXT_CHARS, Predictor


class FakeTTSModel:
    sample_rate = 48000


class FakeModel:
    def __init__(self):
        self.tts_model = FakeTTSModel()
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return [0.0] * 4800


def predictor_with_fake():
    predictor = Predictor()
    predictor.model = FakeModel()
    return predictor


def test_plain_generation_forwards_only_core_kwargs():
    predictor = predictor_with_fake()

    wav, sample_rate = predictor.predict(text="Xin chao.")

    assert sample_rate == 48000
    assert len(wav) == 4800
    assert predictor.model.calls == [
        {
            "text": "Xin chao.",
            "cfg_value": 2.0,
            "inference_timesteps": 10,
            "normalize": False,
            "retry_badcase": True,
        }
    ]


def test_cloning_paths_are_forwarded():
    predictor = predictor_with_fake()

    predictor.predict(
        text="Day la cau trich.",
        reference_wav_path="/tmp/ref.wav",
        prompt_wav_path="/tmp/prompt.wav",
        prompt_text="Ban ghi giong mau.",
    )

    call = predictor.model.calls[0]
    assert call["reference_wav_path"] == "/tmp/ref.wav"
    assert call["prompt_wav_path"] == "/tmp/prompt.wav"
    assert call["prompt_text"] == "Ban ghi giong mau."


def test_empty_text_is_rejected_before_generation():
    predictor = predictor_with_fake()

    with pytest.raises(ValueError, match="non-empty"):
        predictor.predict(text="  ")

    assert predictor.model.calls == []


def test_overlong_text_is_rejected_before_generation():
    predictor = predictor_with_fake()

    with pytest.raises(ValueError, match="too long"):
        predictor.predict(text="a" * (MAX_TEXT_CHARS + 1))

    assert predictor.model.calls == []


def test_prompt_wav_without_prompt_text_is_rejected_before_generation():
    predictor = predictor_with_fake()

    with pytest.raises(ValueError, match="prompt_wav_path and prompt_text"):
        predictor.predict(text="Xin chao.", prompt_wav_path="/tmp/prompt.wav")

    assert predictor.model.calls == []


def test_load_model_wiring_and_lazy_load_once(monkeypatch):
    calls = []

    class FakeVoxCPM:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls.append((model_id, kwargs))
            return FakeModel()

    fake_voxcpm = types.ModuleType("voxcpm")
    fake_voxcpm.VoxCPM = FakeVoxCPM
    monkeypatch.setitem(sys.modules, "voxcpm", fake_voxcpm)

    predictor = Predictor()
    predictor.predict(text="Xin chao.")
    predictor.predict(text="Cau thu hai.")

    assert calls == [
        (
            "openbmb/VoxCPM2",
            {"load_denoiser": False, "local_files_only": True},
        )
    ]


def test_setup_loads_model_eagerly_and_predict_reuses_it(monkeypatch):
    calls = []

    class FakeVoxCPM:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls.append((model_id, kwargs))
            return FakeModel()

    fake_voxcpm = types.ModuleType("voxcpm")
    fake_voxcpm.VoxCPM = FakeVoxCPM
    monkeypatch.setitem(sys.modules, "voxcpm", fake_voxcpm)

    predictor = Predictor()
    predictor.setup()

    assert predictor.model is not None
    assert len(calls) == 1

    predictor.setup()
    predictor.predict(text="Xin chao.")

    assert len(calls) == 1


def test_seed_is_applied_to_torch_and_numpy(monkeypatch):
    applied = {}

    fake_torch = types.ModuleType("torch")
    fake_torch.manual_seed = lambda value: applied.__setitem__("torch", value)
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        manual_seed_all=lambda value: applied.__setitem__("torch_cuda_all", value),
    )
    fake_torch.cuda = fake_cuda

    fake_numpy = types.ModuleType("numpy")
    fake_numpy.random = types.SimpleNamespace(
        seed=lambda value: applied.__setitem__("numpy", value)
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "numpy", fake_numpy)

    predictor = predictor_with_fake()
    predictor.predict(text="Xin chao.", seed=42)

    assert applied == {"torch": 42, "torch_cuda_all": 42, "numpy": 42}


def test_no_seed_leaves_random_state_untouched(monkeypatch):
    applied = []

    fake_torch = types.ModuleType("torch")
    fake_torch.manual_seed = lambda value: applied.append(("torch", value))
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        manual_seed_all=lambda value: applied.append(("torch_cuda_all", value)),
    )
    fake_numpy = types.ModuleType("numpy")
    fake_numpy.random = types.SimpleNamespace(
        seed=lambda value: applied.append(("numpy", value))
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "numpy", fake_numpy)

    predictor = predictor_with_fake()
    predictor.predict(text="Xin chao.")

    assert applied == []


def test_negative_seed_wraps_into_numpy_range(monkeypatch):
    applied = {}

    fake_torch = types.ModuleType("torch")
    fake_torch.manual_seed = lambda value: applied.__setitem__("torch", value)
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        manual_seed_all=lambda value: applied.__setitem__("torch_cuda_all", value),
    )
    fake_numpy = types.ModuleType("numpy")
    fake_numpy.random = types.SimpleNamespace(
        seed=lambda value: applied.__setitem__("numpy", value)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "numpy", fake_numpy)

    predict.apply_seed(-1)

    assert applied == {"torch": 4294967295, "numpy": 4294967295}

from predict import MAX_TEXT_CHARS
from rp_schema import input_error


def valid_input(**overrides):
    job_input = {"text": "Xin chao, day la mot cau thu nghiem."}
    job_input.update(overrides)
    return job_input


def test_plain_text_is_valid():
    assert input_error(valid_input()) is None


def test_hifi_cloning_is_valid():
    job_input = valid_input(
        prompt_audio="https://example.com/ref.wav",
        prompt_text="Ban ghi giong mau.",
        reference_audio="https://example.com/ref.wav",
    )
    assert input_error(job_input) is None


def test_empty_text_is_rejected():
    assert input_error(valid_input(text="   ")) == "text must be a non-empty string"


def test_overlong_text_is_rejected():
    error = input_error(valid_input(text="a" * (MAX_TEXT_CHARS + 1)))
    assert error is not None and "too long" in error


def test_both_reference_sources_are_rejected():
    job_input = valid_input(
        reference_audio="https://example.com/ref.wav",
        reference_audio_base64="UklGRg==",
    )
    error = input_error(job_input)
    assert error is not None and "reference_audio" in error


def test_prompt_audio_without_prompt_text_is_rejected():
    job_input = valid_input(prompt_audio="https://example.com/prompt.wav")
    error = input_error(job_input)
    assert error is not None and "prompt_text is required" in error


def test_prompt_text_without_prompt_audio_is_rejected():
    job_input = valid_input(prompt_text="Ban ghi giong mau.")
    error = input_error(job_input)
    assert error is not None and "prompt_text requires" in error


def test_both_prompt_sources_are_rejected():
    job_input = valid_input(
        prompt_audio="https://example.com/prompt.wav",
        prompt_audio_base64="UklGRg==",
        prompt_text="Ban ghi giong mau.",
    )
    error = input_error(job_input)
    assert error is not None and "prompt_audio" in error


def test_prompt_base64_without_prompt_text_is_rejected():
    job_input = valid_input(prompt_audio_base64="UklGRg==")
    error = input_error(job_input)
    assert error is not None and "prompt_text is required" in error


def test_cfg_value_out_of_range_is_rejected():
    error = input_error(valid_input(cfg_value=9.0))
    assert error is not None and "cfg_value" in error


def test_inference_timesteps_out_of_range_is_rejected():
    error = input_error(valid_input(inference_timesteps=0))
    assert error is not None and "inference_timesteps" in error


def test_negative_seed_is_rejected():
    error = input_error(valid_input(seed=-1))
    assert error is not None and "seed" in error

import base64
import os
import tempfile

import requests
import runpod
import soundfile as sf
from runpod.serverless.utils import download_files_from_urls, rp_cleanup, rp_debugger
from runpod.serverless.utils.rp_validator import validate

import predict
from rp_schema import INPUT_VALIDATIONS, input_error


MAX_INLINE_BASE64_BYTES = 8 * 1024 * 1024

MODEL = predict.Predictor()
MODEL.setup()


def base64_to_tempfile(base64_file):
    decoded = base64.b64decode(base64_file, validate=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
        temp_file.write(decoded)

    return temp_file.name


def resolve_audio(job_id, url, encoded, label):
    if url:
        downloaded = download_files_from_urls(job_id, [url])
        path = downloaded[0] if downloaded else None
        if not path or not os.path.exists(path):
            raise ValueError(f"failed to download {label} from URL")
        return path
    if encoded:
        return base64_to_tempfile(encoded)
    return None


def upload_wav(upload_url, wav_path):
    with open(wav_path, "rb") as wav_file:
        response = requests.put(
            upload_url,
            data=wav_file,
            headers={"Content-Type": "audio/wav"},
            timeout=300,
        )
    response.raise_for_status()


@rp_debugger.FunctionTimer
def run_voxcpm_job(job):
    job_input = job['input']

    with rp_debugger.LineTimer('validation_step'):
        input_validation = validate(job_input, INPUT_VALIDATIONS)

        if 'errors' in input_validation:
            return {"error": input_validation['errors']}
        job_input = input_validation['validated_input']

    error = input_error(job_input)
    if error:
        return {"error": error}

    temp_files = []

    try:
        try:
            reference_path = resolve_audio(
                job['id'],
                job_input.get('reference_audio'),
                job_input.get('reference_audio_base64'),
                "reference_audio",
            )
            if reference_path:
                temp_files.append(reference_path)

            prompt_path = resolve_audio(
                job['id'],
                job_input.get('prompt_audio'),
                job_input.get('prompt_audio_base64'),
                "prompt_audio",
            )
            if prompt_path:
                temp_files.append(prompt_path)
        except ValueError as exc:
            return {"error": str(exc)}

        with rp_debugger.LineTimer('prediction_step'):
            wav, sample_rate = MODEL.predict(
                text=job_input["text"],
                cfg_value=job_input["cfg_value"],
                inference_timesteps=job_input["inference_timesteps"],
                seed=job_input.get("seed"),
                normalize=job_input["normalize"],
                retry_badcase=job_input["retry_badcase"],
                reference_wav_path=reference_path,
                prompt_wav_path=prompt_path,
                prompt_text=job_input.get("prompt_text"),
            )

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as output_file:
            output_path = output_file.name
        temp_files.append(output_path)
        sf.write(output_path, wav, sample_rate)

        result = {
            "model": predict.MODEL_ID,
            "format": "wav",
            "sample_rate": sample_rate,
            "duration_sec": round(len(wav) / sample_rate, 3),
            "size_bytes": os.path.getsize(output_path),
        }

        if job_input.get("output_upload_url"):
            with rp_debugger.LineTimer('upload_step'):
                upload_wav(job_input["output_upload_url"], output_path)
            return result

        with open(output_path, "rb") as wav_file:
            encoded = base64.b64encode(wav_file.read()).decode("ascii")
        if len(encoded) > MAX_INLINE_BASE64_BYTES:
            return {
                "error": (
                    f"generated audio is {result['size_bytes']} bytes, too large to return inline; "
                    "provide output_upload_url"
                )
            }
        result["audio_base64"] = encoded
        return result
    finally:
        with rp_debugger.LineTimer('cleanup_step'):
            for temp_file in temp_files:
                try:
                    os.remove(temp_file)
                except FileNotFoundError:
                    pass
            rp_cleanup.clean(['input_objects'])


if __name__ == "__main__":
    runpod.serverless.start({"handler": run_voxcpm_job})

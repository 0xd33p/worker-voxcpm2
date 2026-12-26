# VoxCPM2 — RunPod Serverless Worker

[![Runpod](https://api.runpod.io/badge/0xd33p/worker-voxcpm2)](https://console.runpod.io/hub/listing/0xd33p/worker-voxcpm2)

---

Text-to-speech worker for RunPod based on [VoxCPM2](https://github.com/OpenBMB/VoxCPM) (`openbmb/VoxCPM2`, 2B params, ~8GB VRAM, 48kHz output, 30 languages including Vietnamese). Model weights are baked into the image at build time, a single model instance is loaded per worker, and input validation/cleanup follow the same patterns.

Unlike transcription, the result here is a binary audio file, so it cannot travel inside the RunPod JSON response (10MB payload limit). The caller passes a presigned PUT URL (`output_upload_url`, e.g. Cloudflare R2) — the worker uploads the generated wav there and returns only metadata. **No storage keys ever enter the endpoint.**

## Input

| Input | Type | Description |
| --- | --- | --- |
| `text` | str (required) | Text to synthesize, max 2000 chars. Voice-design instructions go at the start in parentheses, e.g. `(A young woman, gentle voice)Hello!` |
| `cfg_value` | float | Guidance scale, default `2.0` (range 1.0–3.0) |
| `inference_timesteps` | int | Diffusion steps, default `10` (recommended 4–30) |
| `seed` | int | Optional. Applied to numpy/torch RNGs before generation for reproducible runs |
| `normalize` | bool | Expand numbers/dates via text normalization, default `False` |
| `retry_badcase` | bool | Retry automatically when generated length is abnormal, default `True` |
| `reference_audio` | str | URL of reference voice audio (controllable cloning, no transcript needed) |
| `reference_audio_base64` | str | Base64-encoded reference audio. XOR with `reference_audio` |
| `prompt_audio` | str | URL of prompt audio for hi-fi cloning |
| `prompt_audio_base64` | str | Base64-encoded prompt audio. XOR with `prompt_audio` |
| `prompt_text` | str | Exact transcript of the prompt audio. Required with prompt audio, rejected without it |
| `output_upload_url` | str | Presigned PUT URL for a `audio/wav` object. The worker uploads the result wav here. If omitted, the wav is returned inline as `audio_base64` (only for short outputs; encoded size capped at 8MB) |

Output metadata:

```json
{
  "model": "openbmb/VoxCPM2",
  "format": "wav",
  "sample_rate": 48000,
  "duration_sec": 3.42,
  "size_bytes": 328114
}
```

How to call the endpoint (curl, job status, error handling, presigned URLs): see [docs/api.md](docs/api.md).

### Examples

Plain TTS / voice design:

```json
{
  "input": {
    "text": "(A young woman, gentle and sweet voice)Hello, welcome to VoxCPM!",
    "cfg_value": 2.0,
    "inference_timesteps": 10,
    "output_upload_url": "https://<bucket>.r2.cloudflarestorage.com/results/abc.wav?X-Amz-Signature=..."
  }
}
```

Controllable cloning (clone timbre from a reference clip, steer style via the parenthesised instruction):

```json
{
  "input": {
    "text": "(slightly faster, cheerful tone)This is a cloned voice with style control.",
    "reference_audio": "https://<presigned-get-url>/speaker.wav",
    "output_upload_url": "https://<bucket>.r2.cloudflarestorage.com/results/abc.wav?X-Amz-Signature=..."
  }
}
```

Hi-fi cloning (highest similarity — reference audio plus its exact transcript):

```json
{
  "input": {
    "text": "This is a high-fidelity cloned voice.",
    "reference_audio": "https://<presigned-get-url>/speaker.wav",
    "prompt_audio": "https://<presigned-get-url>/speaker.wav",
    "prompt_text": "The exact transcript of speaker.wav goes here.",
    "output_upload_url": "https://<bucket>.r2.cloudflarestorage.com/results/abc.wav?X-Amz-Signature=..."
  }
}
```

## Client script

`scripts/synthesize.py` sends one synthesis through R2 + RunPod and downloads the wav locally:

```bash
cp .env.example .env   # fill in keys, chmod 600
uv run --no-project --with boto3 --with requests \
  python scripts/synthesize.py --text "Xin chào, đây là thử nghiệm." --output out.wav
```

| Flag | Meaning |
| --- | --- |
| `--text-file essay.txt` | Read text from a file instead of `--text` |
| `--reference-audio speaker.wav` | Clone voice from this clip |
| `--prompt-audio speaker.wav --prompt-text "..."` | Hi-fi cloning (both flags together) |
| `--cfg-value 1.8 --inference-timesteps 10 --seed 42` | Generation tuning |
| `--normalize` | Normalize numbers/dates |
| `--keep` | Keep uploaded reference/prompt objects in R2 |
| `--keep-result` | Keep the result object in R2 after downloading |
| `--timeout 900` | Seconds to wait for the job |

## Deploy

1. Create a public GitHub repo from this folder. Settings → Actions → General → allow Actions to create/approve pull requests.
2. Add secrets `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`, `RUNPOD_API_KEY` and variables `DOCKERHUB_REPO`, `DOCKERHUB_IMG`. Create the public Docker Hub repository.
3. Push — GitHub Actions builds the image (model weights baked in) and pushes to Docker Hub.
4. RunPod → Serverless → New Endpoint → Import from Docker Registry, image `docker.io/<user>/<img>@sha256:<digest>`:
   - GPU 24GB ×1, container disk **40GB** (torch + baked VoxCPM2 weights)
   - Min workers `0`, max `1` (to keep costs down), idle timeout `5`s, FlashBoot on, execution timeout `600000`ms
   - No environment variables
5. Put the endpoint ID in `.env` and run the smoke test:

```bash
uv run --no-project --with boto3 --with requests \
  python scripts/synthesize.py --text "Xin chào, đây là thử nghiệm." --seed 42 --output out.wav
```

Getting a new version live means updating the digest on the endpoint — RunPod never pulls new code on its own. Reuse the shared R2 bucket (`whisper-jobs`): uploads go to `uploads/`, results to `results/` (lifecycle: expire `results/` after 7 days).

## Notes

- The denoiser is disabled (`load_denoiser=False`, as in the upstream quickstart); denoising reference audio is out of scope for this worker.
- `seed` is applied locally because `voxcpm==2.0.3` exposes no seed parameter on `generate()`.
- `voxcpm` is installed with `--no-deps`; only the packages the generation path actually imports are installed (see `builder/requirements.txt`). Torch is pinned to `2.5.1+cu124`.
- Long text (>2000 chars) is rejected deliberately; split long scripts client-side and concatenate the wavs.
- `.runpod/tests.json` is used by CI to test the built image on a temporary RunPod endpoint; it omits `output_upload_url` so the short test sentence comes back as inline base64. Production clients should always pass `output_upload_url`.

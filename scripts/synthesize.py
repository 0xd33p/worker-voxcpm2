#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import time
import uuid
from pathlib import Path

import boto3
import requests
from botocore.config import Config

MAX_TEXT_CHARS = 2000
MAX_AUDIO_BYTES = 50 * 1024 * 1024
ALLOWED_AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus"}
PRESIGN_SECONDS = 1800
FINISHED = {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"}
RUNPOD_BASE = "https://api.runpod.ai/v2"
REPO_ROOT = Path(__file__).resolve().parents[1]


def load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))


def require_env(*names: str) -> None:
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        raise SystemExit(f"missing environment variables: {', '.join(missing)}")


def build_r2_client():
    return boto3.client(
        "s3",
        endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
        config=Config(signature_version="s3v4", retries={"max_attempts": 3}),
    )


def new_upload_key(audio: Path) -> str:
    return f"uploads/{time.strftime('%Y%m%d')}/{uuid.uuid4().hex}{audio.suffix.lower()}"


def upload_audio(client, bucket: str, key: str, audio: Path) -> None:
    content_type = mimetypes.guess_type(audio.name)[0] or "audio/wav"
    client.upload_file(str(audio), bucket, key, ExtraArgs={"ContentType": content_type})


def delete_quietly(client, bucket: str, key: str) -> None:
    try:
        client.delete_object(Bucket=bucket, Key=key)
    except Exception as exc:
        print(f"[r2] failed to delete key={key}: {exc}", file=sys.stderr)


def validate_audio_file(audio: Path) -> Path:
    resolved = audio.expanduser().resolve()
    if not resolved.is_file():
        raise SystemExit(f"file not found: {audio}")
    if resolved.suffix.lower() not in ALLOWED_AUDIO_SUFFIXES:
        raise SystemExit(f"unsupported file type: {resolved.suffix}")
    size = resolved.stat().st_size
    if size > MAX_AUDIO_BYTES:
        raise SystemExit(f"file too large: {size} bytes, limit {MAX_AUDIO_BYTES} bytes")
    return resolved


def presign_download(client, bucket: str, key: str) -> str:
    return client.generate_presigned_url(
        "get_object",
        Params={"Bucket": bucket, "Key": key},
        ExpiresIn=PRESIGN_SECONDS,
    )


def presign_upload(client, bucket: str, key: str) -> str:
    return client.generate_presigned_url(
        "put_object",
        Params={"Bucket": bucket, "Key": key, "ContentType": "audio/wav"},
        ExpiresIn=PRESIGN_SECONDS,
    )


def call_runpod(method: str, path: str, api_key: str, **kwargs) -> dict:
    url = f"{RUNPOD_BASE}/{path}"
    headers = {"Authorization": f"Bearer {api_key}"}
    delay = 2.0
    for attempt in range(5):
        response = requests.request(method, url, headers=headers, timeout=60, **kwargs)
        if response.status_code == 429 or response.status_code >= 500:
            if attempt == 4:
                response.raise_for_status()
            time.sleep(delay)
            delay = min(delay * 2, 30)
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError("unreachable")


def build_input(args, text, reference_url, prompt_url, upload_url) -> dict:
    payload = {
        "text": text,
        "cfg_value": args.cfg_value,
        "inference_timesteps": args.inference_timesteps,
        "normalize": args.normalize,
        "retry_badcase": not args.no_retry_badcase,
        "output_upload_url": upload_url,
    }
    if args.seed is not None:
        payload["seed"] = args.seed
    if reference_url:
        payload["reference_audio"] = reference_url
    if prompt_url:
        payload["prompt_audio"] = prompt_url
        payload["prompt_text"] = args.prompt_text
    return payload


def wait_for_result(endpoint_id: str, api_key: str, runpod_id: str, deadline: float) -> dict:
    interval = 1.0
    while time.monotonic() < deadline:
        status = call_runpod("GET", f"{endpoint_id}/status/{runpod_id}", api_key)
        state = status.get("status")
        print(f"[runpod] {state}", file=sys.stderr)
        if state in FINISHED:
            return status
        time.sleep(interval)
        interval = min(interval * 1.6, 10)
    raise SystemExit("timed out waiting for the Runpod job")


def print_result(status: dict, client, bucket: str, key: str, output: Path, keep_result: bool) -> int:
    output_meta = status.get("output") or {}
    if status.get("status") != "COMPLETED":
        print(f"job ended with {status.get('status')}", file=sys.stderr)
        print(json.dumps(status, ensure_ascii=False, indent=2)[:2000], file=sys.stderr)
        return 1
    if not isinstance(output_meta, dict):
        print(json.dumps(output_meta, ensure_ascii=False), file=sys.stderr)
        return 1
    if output_meta.get("error"):
        print(f"worker error: {output_meta['error']}", file=sys.stderr)
        return 1
    delay = status.get("delayTime") or 0
    execution = status.get("executionTime") or 0
    print(f"[timing] wait={delay}ms run={execution}ms", file=sys.stderr)
    print(
        f"[meta] model={output_meta.get('model')} sample_rate={output_meta.get('sample_rate')} "
        f"duration={output_meta.get('duration_sec')}s size={output_meta.get('size_bytes')}B",
        file=sys.stderr,
    )
    client.download_file(bucket, key, str(output))
    print(f"[r2] downloaded result key={key} to {output}", file=sys.stderr)
    if not keep_result:
        delete_quietly(client, bucket, key)
        print(f"[r2] deleted result key={key}", file=sys.stderr)
    print(output)
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synthesize speech with VoxCPM2 on Runpod.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", default=None, help="text to synthesize")
    group.add_argument("--text-file", type=Path, default=None, help="file containing the text to synthesize")
    parser.add_argument("--reference-audio", type=Path, default=None, help="reference voice audio for cloning")
    parser.add_argument("--prompt-audio", type=Path, default=None, help="prompt audio paired with --prompt-text for hi-fi cloning")
    parser.add_argument("--prompt-text", default=None, help="exact transcript of --prompt-audio")
    parser.add_argument("--cfg-value", type=float, default=2.0)
    parser.add_argument("--inference-timesteps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--normalize", action="store_true", help="normalize numbers and dates before synthesis")
    parser.add_argument("--no-retry-badcase", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("output.wav"), help="local path for the result wav")
    parser.add_argument("--keep", action="store_true", help="keep uploaded reference/prompt objects in R2")
    parser.add_argument("--keep-result", action="store_true", help="keep the result object in R2 after downloading")
    parser.add_argument("--timeout", type=float, default=900.0, help="seconds to wait for the job")
    args = parser.parse_args(argv)
    if bool(args.prompt_audio) != bool(args.prompt_text):
        parser.error("--prompt-audio and --prompt-text must be given together")
    if not 0 < args.timeout < PRESIGN_SECONDS:
        parser.error(f"--timeout must be between 1 and {PRESIGN_SECONDS - 1} seconds because presigned URLs expire after {PRESIGN_SECONDS} seconds")
    return args


def resolve_text(args) -> str:
    if args.text_file is not None:
        text = args.text_file.expanduser().read_text(encoding="utf-8")
    else:
        text = args.text or ""
    text = text.strip()
    if not text:
        raise SystemExit("text must be a non-empty string")
    if len(text) > MAX_TEXT_CHARS:
        raise SystemExit(f"text is too long ({len(text)} chars, max {MAX_TEXT_CHARS}); split it into shorter segments")
    return text


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    text = resolve_text(args)
    load_env_file(REPO_ROOT / ".env")
    require_env("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET_NAME", "RUNPOD_API_KEY", "RUNPOD_ENDPOINT_ID")

    bucket = os.environ["R2_BUCKET_NAME"]
    endpoint_id = os.environ["RUNPOD_ENDPOINT_ID"]
    api_key = os.environ["RUNPOD_API_KEY"]
    client = build_r2_client()

    uploaded_keys = []
    output_key = f"results/{time.strftime('%Y%m%d')}/{uuid.uuid4().hex}.wav"
    try:
        reference_url = None
        if args.reference_audio is not None:
            reference_path = validate_audio_file(args.reference_audio)
            reference_key = new_upload_key(reference_path)
            uploaded_keys.append(reference_key)
            upload_audio(client, bucket, reference_key, reference_path)
            reference_url = presign_download(client, bucket, reference_key)
            print(f"[r2] uploaded reference key={reference_key}", file=sys.stderr)

        prompt_url = None
        if args.prompt_audio is not None:
            prompt_path = validate_audio_file(args.prompt_audio)
            prompt_key = new_upload_key(prompt_path)
            uploaded_keys.append(prompt_key)
            upload_audio(client, bucket, prompt_key, prompt_path)
            prompt_url = presign_download(client, bucket, prompt_key)
            print(f"[r2] uploaded prompt key={prompt_key}", file=sys.stderr)

        upload_url = presign_upload(client, bucket, output_key)
        print(f"[r2] result key={output_key}", file=sys.stderr)

        payload = build_input(args, text, reference_url, prompt_url, upload_url)
        submitted = call_runpod("POST", f"{endpoint_id}/run", api_key, json={"input": payload})
        runpod_id = submitted["id"]
        print(f"[runpod] submitted id={runpod_id}", file=sys.stderr)

        deadline = time.monotonic() + args.timeout
        status = wait_for_result(endpoint_id, api_key, runpod_id, deadline)
        return print_result(status, client, bucket, output_key, args.output, args.keep_result)
    finally:
        for key in uploaded_keys:
            if not args.keep:
                delete_quietly(client, bucket, key)
                print(f"[r2] deleted key={key}", file=sys.stderr)
            else:
                print(f"[r2] kept key={key}", file=sys.stderr)
        if not args.keep_result:
            delete_quietly(client, bucket, output_key)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

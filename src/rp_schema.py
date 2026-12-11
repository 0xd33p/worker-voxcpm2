from predict import MAX_TEXT_CHARS

INPUT_VALIDATIONS = {
    'text': {
        'type': str,
        'required': True,
        'default': None
    },
    'cfg_value': {
        'type': float,
        'required': False,
        'default': 2.0
    },
    'inference_timesteps': {
        'type': int,
        'required': False,
        'default': 10
    },
    'seed': {
        'type': int,
        'required': False,
        'default': None
    },
    'normalize': {
        'type': bool,
        'required': False,
        'default': False
    },
    'retry_badcase': {
        'type': bool,
        'required': False,
        'default': True
    },
    'reference_audio': {
        'type': str,
        'required': False,
        'default': None
    },
    'reference_audio_base64': {
        'type': str,
        'required': False,
        'default': None
    },
    'prompt_audio': {
        'type': str,
        'required': False,
        'default': None
    },
    'prompt_audio_base64': {
        'type': str,
        'required': False,
        'default': None
    },
    'prompt_text': {
        'type': str,
        'required': False,
        'default': None
    },
    'output_upload_url': {
        'type': str,
        'required': False,
        'default': None
    },
}


def input_error(job_input):
    text = job_input.get('text')
    if not isinstance(text, str) or not text.strip():
        return 'text must be a non-empty string'
    if len(text) > MAX_TEXT_CHARS:
        return f'text is too long ({len(text)} chars, max {MAX_TEXT_CHARS}); split it into shorter segments'
    if job_input.get('reference_audio') and job_input.get('reference_audio_base64'):
        return 'Provide either reference_audio or reference_audio_base64, not both'
    if job_input.get('prompt_audio') and job_input.get('prompt_audio_base64'):
        return 'Provide either prompt_audio or prompt_audio_base64, not both'
    prompt_source = job_input.get('prompt_audio') or job_input.get('prompt_audio_base64')
    if prompt_source and not job_input.get('prompt_text'):
        return 'prompt_text is required when prompt_audio or prompt_audio_base64 is provided'
    if job_input.get('prompt_text') and not prompt_source:
        return 'prompt_text requires prompt_audio or prompt_audio_base64'
    cfg_value = job_input.get('cfg_value')
    if cfg_value is not None and not 1.0 <= cfg_value <= 3.0:
        return 'cfg_value must be between 1.0 and 3.0'
    inference_timesteps = job_input.get('inference_timesteps')
    if inference_timesteps is not None and not 1 <= inference_timesteps <= 100:
        return 'inference_timesteps must be between 1 and 100'
    seed = job_input.get('seed')
    if seed is not None and not 0 <= seed <= 4294967295:
        return 'seed must be between 0 and 4294967295'
    return None

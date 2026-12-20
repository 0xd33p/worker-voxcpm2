import random
import threading

MODEL_ID = "openbmb/VoxCPM2"
MAX_TEXT_CHARS = 2000


def apply_seed(seed):
    import numpy as np
    import torch

    seed = int(seed) % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Predictor:
    def __init__(self):
        self.model = None
        self.model_lock = threading.Lock()

    def setup(self):
        # Load at worker start so the weights are already on the GPU when the
        # first job arrives (and captured by FlashBoot), not inside that job.
        with self.model_lock:
            if self.model is None:
                self.model = self.load_model()

    def load_model(self):
        from voxcpm import VoxCPM

        print(f"Loading model: {MODEL_ID}...")
        model = VoxCPM.from_pretrained(
            MODEL_ID,
            load_denoiser=False,
            local_files_only=True,
        )
        print(f"Model {MODEL_ID} loaded successfully.")
        return model

    def predict(
        self,
        text,
        cfg_value=2.0,
        inference_timesteps=10,
        seed=None,
        normalize=False,
        retry_badcase=True,
        reference_wav_path=None,
        prompt_wav_path=None,
        prompt_text=None,
    ):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if len(text) > MAX_TEXT_CHARS:
            raise ValueError(
                f"text is too long ({len(text)} chars, max {MAX_TEXT_CHARS}); split it into shorter segments"
            )
        if (prompt_wav_path is None) != (prompt_text is None):
            raise ValueError("prompt_wav_path and prompt_text must both be provided or both be None")

        generate_kwargs = {
            "text": text,
            "cfg_value": cfg_value,
            "inference_timesteps": inference_timesteps,
            "normalize": normalize,
            "retry_badcase": retry_badcase,
        }
        if reference_wav_path is not None:
            generate_kwargs["reference_wav_path"] = reference_wav_path
        if prompt_wav_path is not None:
            generate_kwargs["prompt_wav_path"] = prompt_wav_path
        if prompt_text is not None:
            generate_kwargs["prompt_text"] = prompt_text

        with self.model_lock:
            if self.model is None:
                self.model = self.load_model()
            if seed is not None:
                apply_seed(seed)
            wav = self.model.generate(**generate_kwargs)

        return wav, self.model.tts_model.sample_rate

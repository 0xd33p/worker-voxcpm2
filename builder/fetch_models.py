import os

SUPPORTED_MODELS = ["openbmb/VoxCPM2"]


def selected_models(value):
    if not value:
        return list(SUPPORTED_MODELS)
    models = value.split()
    if not models:
        return list(SUPPORTED_MODELS)
    unknown = [name for name in models if name not in SUPPORTED_MODELS]
    if unknown:
        raise ValueError(f"unknown VOXCPM_MODELS: {', '.join(unknown)}")
    return models


def download_model_weights(selected_model):
    from huggingface_hub import snapshot_download

    print(f"Downloading {selected_model}...")
    snapshot_download(selected_model)
    print(f"Finished downloading {selected_model}.")


if __name__ == "__main__":
    for model_name in selected_models(os.environ.get("VOXCPM_MODELS")):
        download_model_weights(model_name)

    print("Finished downloading models.")

import modal

app = modal.App("download-gpt-oss-20b-chiragop36")

# Create volume for the new profile
volume = modal.Volume.from_name(
    "gpt-oss-model-weights-chiragop36", create_if_missing=True
)

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "huggingface_hub", "hf-transfer"
)


@app.function(
    image=image,
    volumes={"/models": volume},
    timeout=7200,
)
def download_model():
    from huggingface_hub import snapshot_download
    import os

    # Set HF token directly
    os.environ["HF_TOKEN"] = "REDACTED"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    model_name = "openai/gpt-oss-20b"
    cache_dir = "/models"

    print(f"Downloading {model_name} to {cache_dir}")

    snapshot_download(
        model_name,
        cache_dir=cache_dir,
        local_dir=f"{cache_dir}/openai/gpt-oss-20b",
        local_dir_use_symlinks=False,
        token=os.environ["HF_TOKEN"],
    )

    volume.commit()
    print(f"Model downloaded and volume committed successfully!")


@app.local_entrypoint()
def main():
    download_model.remote()

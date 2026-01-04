import modal

app = modal.App("model-downloader")

volume = modal.Volume.from_name("gpt-oss-model-weights", create_if_missing=True)

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu24.04",
        add_python="3.11",
    )
    .apt_install("git")
    .run_commands("pip install --upgrade pip")
    .run_commands(
        "pip install torch==2.9.0 torchvision torchaudio triton --extra-index-url https://download.pytorch.org/whl/cu128"
    )
    .run_commands(
        "pip install 'transformers>=4.57.1,!=4.57.2' sentence-transformers numpy==2.2.0 pandas polars datasets==3.2.0 scipy 'openai-harmony>=0.0.8' sentencepiece protobuf msgspec"
    )
    .run_commands("pip install vllm==0.13.0")
)


@app.function(image=image, volumes={"/models": volume}, timeout=3600)
def download():
    from huggingface_hub import snapshot_download
    import os

    # Use hf_transfer for much faster downloads if available
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    repo_id = "openai/gpt-oss-20b"
    print(f"Starting download of {repo_id}...")

    snapshot_download(
        repo_id=repo_id,
        local_dir=f"/models/{repo_id}",
        local_dir_use_symlinks=False,
        ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
    )

    volume.commit()
    print("Download complete and volume committed.")


if __name__ == "__main__":
    with app.run():
        download.remote()

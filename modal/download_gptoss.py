import modal

app = modal.App("download-gptoss")

image = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub")

@app.function(image=image, timeout=3600)
def download_model():
    from huggingface_hub import snapshot_download
    import os
    
    model_id = "openai/gpt-oss-20b"
    cache_dir = "/models"
    
    print(f"Downloading {model_id} to {cache_dir}...")
    snapshot_download(
        repo_id=model_id,
        cache_dir=cache_dir,
        local_dir=f"{cache_dir}/{model_id}",
        local_dir_use_symlinks=False,
    )
    print(f"Download complete!")

@app.local_entrypoint()
def main():
    download_model.remote()

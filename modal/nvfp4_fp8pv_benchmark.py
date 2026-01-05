"""
NVFP4 FP8 P-Tile Benchmark - Uses Modal Volume for model
"""

import modal
import time

MODEL_PATH = "/models/openai/gpt-oss-20b"
APP_NAME = "nvfp4-fp8pv-test"
VLLM_DRIFT_SRC = "/home/kojoe/CUDA_nvfp4/vllm_drift"
VLLM_NVFP4_SRC = "/home/kojoe/CUDA_nvfp4/vllm_nvfp4"

# Create or get volume for model weights
model_volume = modal.Volume.from_name("gpt-oss-model-weights", create_if_missing=True)

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu24.04",
        add_python="3.11",
    )
    .apt_install("git", "build-essential", "clang", "python3-dev")
    .run_commands("pip install --upgrade pip")
    .run_commands(
        "pip install torch==2.9.0 torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu128"
    )
    .run_commands(
        "pip install flashinfer-python==0.5.3 flashinfer-cubin==0.5.3 flashinfer-jit-cache==0.5.3 --extra-index-url https://flashinfer.ai/whl/cu128"
    )
    .run_commands(
        "pip install 'transformers>=4.57.1,!=4.57.2' sentence-transformers numpy==2.2.0 pandas polars datasets==3.2.0 scipy 'openai-harmony>=0.0.8' sentencepiece protobuf msgspec ninja"
    )
    .run_commands("pip install vllm==0.13.0")
    .run_commands("pip install pybind11 cmake ninja")
    .run_commands("pip install -v 'git+https://github.com/triton-lang/triton.git@main'")
    .run_commands("pip install jupyter_client ipykernel huggingface_hub")
    .add_local_dir(
        VLLM_DRIFT_SRC,
        remote_path="/root/vllm-drift-repo",
        copy=True,
    )
    .run_commands(
        "cp -rfv /root/vllm-drift-repo/vllm/* /usr/local/lib/python3.11/site-packages/vllm/ && "
        "find /usr/local/lib/python3.11/site-packages/vllm -name '__pycache__' -type d -exec rm -rf {} + && "
        "find /usr/local/lib/python3.11/site-packages/vllm -name '*.pyc' -delete && "
        "echo 'Copying vllm-drift v4 - AGGRESSIVE CLEANUP'"
    )
    .add_local_dir(
        VLLM_NVFP4_SRC,
        remote_path="/root/vllm_nvfp4",
        copy=True,
        ignore=[".git"],
    )
    .run_commands(
        "cd /root/vllm_nvfp4 && CC=clang CXX=clang++ python3 setup.py install"
    )
    .run_commands("echo 'Cache bust v5'")
)

app = modal.App(APP_NAME, image=image)


@app.function(gpu="H100", timeout=3600, volumes={"/models": model_volume})
def run_benchmark():
    import os
    import gc
    import torch
    import inspect
    from vllm.v1 import kv_cache_interface

    print(
        "DEBUG: SlidingWindowSpec fields:",
        kv_cache_interface.SlidingWindowSpec.__dataclass_fields__.keys(),
    )
    print("DEBUG: kv_cache_interface file:", kv_cache_interface.__file__)
    try:
        print(
            "DEBUG: SlidingWindowSpec source:\n",
            inspect.getsource(kv_cache_interface.SlidingWindowSpec),
        )
        print(
            "DEBUG: File content (head):\n",
            open(kv_cache_interface.__file__).read()[:1000],
        )
    except Exception as e:
        print(f"DEBUG: Could not read source: {e}")

    # Check if model exists, download if not
    if not os.path.exists(MODEL_PATH):
        print("Model not found, downloading...")
        from huggingface_hub import snapshot_download

        snapshot_download("openai/gpt-oss-20b", local_dir=MODEL_PATH)
        model_volume.commit()

    from vllm import LLM, SamplingParams

    prompt = "Explain Einstein's theory of special relativity in detail."
    sampling_params = SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=True)

    # print("\n=== BF16 BASELINE ===")
    # llm = LLM(
    #     model=MODEL_PATH, dtype="bfloat16", max_model_len=512, enforce_eager=False
    # )
    # start = time.time()
    # out = llm.generate([prompt], sampling_params)
    # bf16_time = time.time() - start
    # bf16_toks = len(out[0].outputs[0].token_ids)
    # bf16_tps = bf16_toks / bf16_time
    # print(f"BF16 Generated: {out[0].outputs[0].text[:200]}...")
    # print(f"BF16: {bf16_toks} tokens in {bf16_time:.2f}s = {bf16_tps:.2f} tok/s")
    # del llm
    # gc.collect()
    # torch.cuda.empty_cache()

    print("\n=== NVFP4 FP8 P-TILE ===")
    llm = LLM(
        model=MODEL_PATH,
        dtype="bfloat16",
        max_model_len=512,
        enforce_eager=False,
        kv_cache_dtype="nvfp4",
    )
    start = time.time()
    out = llm.generate([prompt], sampling_params)
    nvfp4_time = time.time() - start
    nvfp4_toks = len(out[0].outputs[0].token_ids)
    nvfp4_tps = nvfp4_toks / nvfp4_time
    print(f"NVFP4 Generated: {out[0].outputs[0].text[:200]}...")
    print(f"NVFP4: {nvfp4_toks} tokens in {nvfp4_time:.2f}s = {nvfp4_tps:.2f} tok/s")

    # print(f"\n=== SPEEDUP: {nvfp4_tps/bf16_tps:.2f}x ===")


@app.local_entrypoint()
def main():
    run_benchmark.remote()

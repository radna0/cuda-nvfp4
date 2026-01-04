"""
End-to-End vLLM Inference Benchmark with NVFP4
Uses pre-built vLLM and injects patches.
"""

import modal

app = modal.App("vllm-nvfp4-inference-benchmark")

# Pre-built vLLM image with injected patches
vllm_image = (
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
        "pip install flashinfer-python==0.5.3 flashinfer-cubin==0.5.3 flashinfer-jit-cache==0.5.3 --extra-index-url https://flashinfer.ai/whl/cu128"
    )
    .run_commands(
        "pip install 'transformers>=4.57.1,!=4.57.2' sentence-transformers numpy==2.2.0 pandas polars datasets==3.2.0 scipy 'openai-harmony>=0.0.8' sentencepiece protobuf msgspec"
    )
    .run_commands("pip install vllm==0.13.0")
    .run_commands(
        "pip install pybind11 ninja wheel setuptools"
    )  # Install build deps for vllm_nvfp4
    .add_local_dir(
        "/home/kojoe/CUDA_nvfp4/vllm_nvfp4",
        remote_path="/root/vllm_nvfp4",
        copy=True,
    )
    .run_commands(
        "PYTHONPATH=/root/vllm_nvfp4 cd /root/vllm_nvfp4 && CC=g++ CXX=g++ pip install . --no-build-isolation"
    )
    .add_local_dir(
        "/home/kojoe/CUDA_nvfp4/vllm_drift/vllm",
        remote_path="/root/vllm-drift-src",
        copy=True,
    )
    .run_commands(
        "cp -rfv /root/vllm-drift-src/* /usr/local/lib/python3.11/site-packages/vllm/"
    )
    .run_commands(
        "find /usr/local/lib/python3.11/site-packages/vllm -name '__pycache__' -type d -exec rm -rf {} +"
    )
    .env({"VLLM_USE_V1": "1"})
)


# Attach the volume containing model weights
model_volume = modal.Volume.from_name("gpt-oss-model-weights")


@app.function(
    gpu="H100",
    image=vllm_image,
    volumes={"/models": model_volume},
    timeout=1800,
)
def run_nvfp4_inference_benchmark():
    import time
    import os
    from vllm import LLM, SamplingParams

    # GPT-OSS-120B path in the volume
    MODEL_PATH = "/models/openai/gpt-oss-120b"

    # DEBUG: Check if patch is applied and recognized
    print("DEBUG: Checking vllm/config/cache.py content...")
    import vllm.config.cache

    with open(vllm.config.cache.__file__, "r") as f:
        content = f.read()
        if "nvfp4" in content:
            print("SUCCESS: 'nvfp4' found in vllm/config/cache.py on DISK")
        else:
            print("FAILURE: 'nvfp4' NOT found in vllm/config/cache.py on DISK")

    print(f"DEBUG: Runtime CacheDType: {vllm.config.cache.CacheDType}")

    print("\n" + "=" * 60)
    print("Initializing LLM with kv_cache_dtype='nvfp4'")
    print("=" * 60)

    # Force usage of V1 engine (as per user requirement)
    os.environ["VLLM_USE_V1"] = "1"

    try:
        llm = LLM(
            model=MODEL_PATH,
            kv_cache_dtype="nvfp4",
            enforce_eager=True,  # V8: Disable CUDA graphs to save ~0.7-1GB
            trust_remote_code=True,
            gpu_memory_utilization=0.9,  # V8: STRICT 0.9 REQUIREMENT
            max_model_len=1024,  # Target length
            max_num_seqs=32,  # Lowered to save activation memory
        )
    except Exception as e:
        print(f"FAILED to init LLM: {e}")
        import traceback

        traceback.print_exc()
        return

    # Use a realistic prompt for 20B model
    prompts = ["Explain the importance of open source in AI development."] * 50
    sampling_params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=128)

    print("Warming up...")
    llm.generate(prompts[:2], sampling_params)

    print("Running Benchmark...")
    start = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params)
    end = time.perf_counter()

    total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    duration = end - start
    tps = total_tokens / duration

    print(f"\n{'='*60}")
    print(f"NVFP4 Inference Benchmark Results")
    print(f"{'='*60}")
    print(f"Total Tokens: {total_tokens}")
    print(f"Duration:     {duration:.2f} s")
    print(f"Throughput:   {tps:.2f} tok/s")
    print(f"{'='*60}")

    return tps


if __name__ == "__main__":
    with app.run():
        result = run_nvfp4_inference_benchmark.remote()
        print(f"\n✅ Final Result: {result:.2f} tok/s")

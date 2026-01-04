import os
import modal

# Configuration
MODEL = "/models/openai/gpt-oss-20b"
APP_NAME = "nvfp4-performance-tuning"
VLLM_DRIFT_SRC = "/home/kojoe/CUDA_nvfp4/vllm_drift/vllm"
VLLM_NVFP4_SRC = "/home/kojoe/CUDA_nvfp4/vllm_nvfp4"

# Define the image matching the BF16 baseline with build tools added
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
    .run_commands(
        "pip install -v 'git+https://github.com/triton-lang/triton.git@main'"
    )
    .add_local_dir(
        VLLM_DRIFT_SRC,
        remote_path="/root/vllm-drift-src",
        copy=True,
    )
    .run_commands(
        "cp -rfv /root/vllm-drift-src/* /usr/local/lib/python3.11/site-packages/vllm/",
        "find /usr/local/lib/python3.11/site-packages/vllm -name '__pycache__' -type d -exec rm -rf {} +",
    )
    .add_local_dir(
        VLLM_NVFP4_SRC,
        remote_path="/root/vllm_nvfp4",
        copy=True,
    )
    .run_commands(
        "cd /root/vllm_nvfp4 && CC=clang CXX=clang++ python3 setup.py install",
    )
)

app = modal.App(APP_NAME, image=image)


@app.function(
    gpu="H100",
    timeout=3600,
    volumes={"/models": modal.Volume.from_name("gpt-oss-model-weights-ads-70439")},
    env={
        "VLLM_ATTENTION_BACKEND": "TRITON_ATTN",
    },
)
def benchmark_nvfp4_only():
    import sys
    import torch
    import time
    from vllm import LLM, SamplingParams
    import numpy as np

    # Diagnostics and forced offline mode
    import os
    import shutil

    # CRITICAL: Clear Triton cache to prevent old kernel versions from being used
    triton_cache = os.path.expanduser("~/.triton/cache")
    if os.path.exists(triton_cache):
        print(f"Clearing Triton cache: {triton_cache}")
        shutil.rmtree(triton_cache)

    # Path diagnostic for unified_attention
    try:
        from vllm.attention.ops.triton_unified_attention import unified_attention
        import inspect

        print(f"✓ unified_attention found at: {inspect.getfile(unified_attention)}")
    except Exception as e:
        print(f"✗ Could not locate unified_attention: {e}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["VLLM_CONFIGURE_LOGGING"] = "1"

    # Ensure our local vllm_nvfp4 is patchable
    try:
        import vllm_nvfp4

        print(f"✓ vllm_nvfp4 found: {vllm_nvfp4.__file__}")
    except ImportError:
        print("✗ vllm_nvfp4 NOT found")

    # Benchmarking parameters - MATCHING BF16 BASELINE
    PROMPTS = [
        "Explain the theory of relativity in simple terms.",
        "Write a Python function to calculate fibonacci numbers.",
        "What are the key differences between TCP and UDP?",
        "Describe the process of photosynthesis step by step.",
    ]
    NUM_TOKENS = 256
    WARMUP_RUNS = 3
    BENCHMARK_RUNS = 5

    print(f"\n{'='*60}")
    print(f"Testing: NVFP4 (kv_cache_dtype=nvfp4, enforce_eager=False)")
    print(f"{'='*60}")

    import triton
    import triton.language as tl

    print(f"DEBUG: Triton version: {triton.__version__}")
    try:
        print(f"DEBUG: tl.dot_scaled exists: {hasattr(tl, 'dot_scaled')}")
        if hasattr(tl, "dot_scaled"):
            import inspect

            print(f"DEBUG: tl.dot_scaled signature: {inspect.signature(tl.dot_scaled)}")
    except Exception as e:
        print(f"DEBUG: Error checking dot_scaled: {e}")
    try:
        print(
            f"DEBUG: Triton tl attributes: {[attr for attr in dir(tl) if 'float8' in attr or 'fp8' in attr]}"
        )
    except Exception as e:
        print(f"DEBUG: Could not list tl attributes: {e}")

    model_path = os.path.abspath(MODEL)
    print(f"DEBUG: Using model path: {model_path}")
    if not os.path.exists(model_path):
        print(f"✗ Model path does not exist: {model_path}")
        # Try to find it
        print("Searching for model files...")
        for root, dirs, files in os.walk("/models"):
            if "config.json" in files:
                print(f"Found config.json at: {root}")
                model_path = root
                break

    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        kv_cache_dtype="nvfp4",
        max_model_len=4096,
        gpu_memory_utilization=0.95,
        max_num_seqs=32,
        disable_log_stats=True,
    )

    sampling_params = SamplingParams(
        max_tokens=NUM_TOKENS,
        temperature=0.0,  # Greedy for stability
    )

    # Warmup
    print("Starting warmup...")
    for _ in range(WARMUP_RUNS):
        llm.generate(PROMPTS, sampling_params)

    # Benchmark
    print("Starting benchmark...")
    start_time = time.perf_counter()
    total_tokens = 0
    for _ in range(BENCHMARK_RUNS):
        outputs = llm.generate(PROMPTS, sampling_params)
        for output in outputs:
            total_tokens += len(output.outputs[0].token_ids)
    end_time = time.perf_counter()

    duration = end_time - start_time
    tps = total_tokens / duration

    print(f"Total time: {duration:.2f}s")
    print(f"Total tokens: {total_tokens}")
    print(f"Throughput: {tps:.2f} tokens/s")

    # Output verification (first prompt)
    print("\nSample Output:")
    print(f"Prompt: {PROMPTS[0]}")
    print(f"Response: {outputs[0].outputs[0].text[:300]}...")

    return tps


@app.local_entrypoint()
def main():
    result = benchmark_nvfp4_only.remote()
    print("\n" + "=" * 70)
    print(f"FINAL NVFP4 THROUGHPUT: {result:.2f} tokens/s")
    print("=" * 70)


if __name__ == "__main__":
    main()

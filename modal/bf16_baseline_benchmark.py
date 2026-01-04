import os
import modal

# Configuration
MODEL = "/models/openai/gpt-oss-20b"
APP_NAME = "bf16-baseline-benchmark"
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
    .run_commands("pip install -v 'git+https://github.com/triton-lang/triton.git@main'")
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
    image=image,
    volumes={"/models": modal.Volume.from_name("gpt-oss-model-weights-ads-70439")},
    env={
        "VLLM_ATTENTION_BACKEND": "TRITON_ATTN",
    },
)
def benchmark_bf16_baseline():
    """Run BF16 baseline benchmark."""
    import time
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    print(f"vLLM version: {vllm.__version__}")

    MODEL = "/models/openai/gpt-oss-20b"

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
    print(f"Testing: BF16 Baseline (kv_cache_dtype='auto', enforce_eager=False)")
    print(f"{'='*60}")

    llm = LLM(
        model=MODEL,
        trust_remote_code=True,
        dtype="bfloat16",
        kv_cache_dtype="auto",  # BF16 baseline
        max_model_len=4096,
        gpu_memory_utilization=0.95,
        max_num_seqs=32,
        enforce_eager=False,
    )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=NUM_TOKENS,
    )

    # Warmup
    print(f"Warming up ({WARMUP_RUNS} runs, CUDA graphs compiling...)...")
    for i in range(WARMUP_RUNS):
        outputs = llm.generate(PROMPTS, sampling_params)
        torch.cuda.synchronize()
        print(f"  Warmup {i+1}/{WARMUP_RUNS} complete")

    # Benchmark
    print(f"Benchmarking ({BENCHMARK_RUNS} runs with CUDA graphs)...")
    times = []
    total_tokens_list = []

    for i in range(BENCHMARK_RUNS):
        torch.cuda.synchronize()
        start = time.perf_counter()
        outputs = llm.generate(PROMPTS, sampling_params)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        times.append(elapsed)

        total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
        total_tokens_list.append(total_tokens)
        tps = total_tokens / elapsed
        print(f"  Run {i+1}: {tps:.1f} tok/s ({total_tokens} tokens in {elapsed:.2f}s)")

    avg_time = sum(times) / len(times)
    avg_tokens = sum(total_tokens_list) / len(total_tokens_list)
    avg_tps = avg_tokens / avg_time

    print(f"\nBF16 Baseline Average: {avg_tps:.1f} tok/s")
    print(f"Sample output (first 300 chars):\n{outputs[0].outputs[0].text[:300]}")

    return {
        "avg_time": avg_time,
        "avg_tps": avg_tps,
        "times": times,
        "sample_output": outputs[0].outputs[0].text[:500],
    }


@app.local_entrypoint()
def main():
    result = benchmark_bf16_baseline.remote()
    print("\n" + "=" * 70)
    print("BF16 BASELINE RESULT")
    print("=" * 70)
    print(f"Throughput: {result['avg_tps']:.1f} tok/s")
    print(f"\nSample output:\n{result['sample_output']}")

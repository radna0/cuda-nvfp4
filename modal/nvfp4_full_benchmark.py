"""
Modal Benchmark: BF16 vs FP8 vs NVFP4 Performance Comparison

NO EAGER MODE - Uses CUDA graphs for maximum performance.
Tests all three KV cache dtypes with Triton Attention backend.
"""

import modal

app = modal.App("nvfp4-full-benchmark")

VLLM_DRIFT_SRC = "/home/kojoe/CUDA_nvfp4/vllm_drift/vllm"
VLLM_NVFP4_SRC = "/home/kojoe/CUDA_nvfp4/vllm_nvfp4"

vllm_image = (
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


@app.function(
    gpu="H100",
    timeout=3600,
    image=vllm_image,
    volumes={"/models": modal.Volume.from_name("gpt-oss-model-weights-ads-70439")},
    env={
        "VLLM_ATTENTION_BACKEND": "TRITON_ATTN",
        "HF_HUB_OFFLINE": "1",
    },
)
def benchmark_all_cache_types():
    """Run performance benchmark comparing BF16 vs FP8 vs NVFP4."""
    import time
    import torch
    import gc
    import vllm
    from vllm import LLM, SamplingParams

    print(f"vLLM version: {vllm.__version__}")
    print(f"vLLM file: {vllm.__file__}")

    # Model configuration - Using openai/gpt-oss-20b
    MODEL = "/models/openai/gpt-oss-20b"

    # Benchmark parameters - 8 prompts for Batch 8
    PROMPTS = [
        "Explain the theory of relativity in simple terms.",
        "Write a Python function to calculate fibonacci numbers.",
        "What are the key differences between TCP and UDP?",
        "Describe the process of photosynthesis step by step.",
        "What is the capital of France and its history?",
        "Summarize the book '1984' by George Orwell.",
        "How do black holes form and what are their properties?",
        "Explain the difference between SQL and NoSQL databases.",
    ]
    NUM_TOKENS = 256
    WARMUP_RUNS = 2
    BENCHMARK_RUNS = 5

    results = {}

    # Test configurations: (cache_dtype, label)
    test_configs = [
        ("auto", "BF16"),
        ("fp8", "FP8"),
        ("nvfp4", "NVFP4"),
    ]

    for cache_dtype, label in test_configs:
        print(f"\n{'='*60}")
        print(f"Testing: {label} (kv_cache_dtype={cache_dtype})")
        print(f"{'='*60}")

        try:
            llm = LLM(
                model=MODEL,
                dtype="bfloat16",
                kv_cache_dtype=cache_dtype,
                max_model_len=512,
                gpu_memory_utilization=0.85,
                enforce_eager=False,  # Use CUDA graphs for performance
            )

            sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=NUM_TOKENS,
                ignore_eos=True,
            )

            # Warmup
            print(f"Warming up ({WARMUP_RUNS} runs)...")
            for i in range(WARMUP_RUNS):
                outputs = llm.generate(PROMPTS, sampling_params)
                torch.cuda.synchronize()

            # Benchmark
            print(f"Benchmarking ({BENCHMARK_RUNS} runs)...")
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
                print(f"  Run {i+1}: {tps:.1f} tok/s")

            avg_time = sum(times) / len(times)
            avg_tokens = sum(total_tokens_list) / len(total_tokens_list)
            avg_tps = avg_tokens / avg_time

            results[label] = {
                "avg_tps": avg_tps,
                "sample": outputs[0].outputs[0].text[:100],
            }

            print(f"\n{label} Average: {avg_tps:.1f} tok/s")

            del llm
            gc.collect()
            torch.cuda.empty_cache()
            time.sleep(2)

        except Exception as e:
            print(f"ERROR with {label}: {e}")
            results[label] = {"error": str(e)}

    # Summary
    print("\n" + "=" * 70)
    print("BENCHMARK SUMMARY (Batch size 8)")
    print("=" * 70)

    for label, data in results.items():
        if "error" in data:
            print(f"{label}: FAILED")
        else:
            print(f"{label}: {data['avg_tps']:.1f} tok/s")

    return results


@app.local_entrypoint()
def main():
    benchmark_all_cache_types.remote()

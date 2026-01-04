"""
Modal Benchmark: BF16 vs FP8 vs NVFP4 Performance Comparison

NO EAGER MODE - Uses CUDA graphs for maximum performance.
Tests all three KV cache dtypes with Triton Attention backend.
"""

import modal

app = modal.App("nvfp4-full-benchmark")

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
    .run_commands("pip install pybind11 ninja wheel setuptools")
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
)


@app.function(
    gpu="H100",
    timeout=3600,
    image=vllm_image,
    env={
        "VLLM_ATTENTION_BACKEND": "TRITON_ATTN",
    },
)
def benchmark_all_cache_types():
    """Run performance benchmark comparing BF16 vs FP8 vs NVFP4."""
    import subprocess

    # Runtime patch to ensure latest code
    print("Patching vLLM site-packages with vllm-drift code...")
    subprocess.run(
        "cp -rf /root/vllm-drift-src/* /usr/local/lib/python3.11/site-packages/vllm/",
        shell=True,
        check=True,
    )
    subprocess.run(
        "find /usr/local/lib/python3.11/site-packages/vllm -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true",
        shell=True,
    )
    print("Patch complete. pycache cleared.")

    import time
    import torch
    import gc
    import vllm
    from vllm import LLM, SamplingParams

    print(f"vLLM version: {vllm.__version__}")
    print(f"vLLM file: {vllm.__file__}")

    # Model configuration - Using openai/gpt-oss-20b
    MODEL = "openai/gpt-oss-20b"

    # Benchmark parameters
    PROMPTS = [
        "Explain the theory of relativity in simple terms.",
        "Write a Python function to calculate fibonacci numbers.",
        "What are the key differences between TCP and UDP?",
        "Describe the process of photosynthesis step by step.",
    ]
    NUM_TOKENS = 256
    WARMUP_RUNS = 3
    BENCHMARK_RUNS = 5

    results = {}

    # Test configurations: (cache_dtype, enforce_eager)
    # NEVER USE EAGER - all tests use CUDA graphs
    test_configs = [
        ("auto", False, "BF16"),  # BF16 baseline
        ("fp8", False, "FP8"),  # FP8
        ("nvfp4", False, "NVFP4"),  # NVFP4 (our implementation)
    ]

    for cache_dtype, enforce_eager, label in test_configs:
        print(f"\n{'='*60}")
        print(
            f"Testing: {label} (kv_cache_dtype={cache_dtype}, enforce_eager={enforce_eager})"
        )
        print(f"{'='*60}")

        try:
            llm = LLM(
                model=MODEL,
                trust_remote_code=True,
                dtype="bfloat16",
                kv_cache_dtype=cache_dtype,
                max_model_len=4096,
                gpu_memory_utilization=0.95,
                enforce_eager=enforce_eager,  # NEVER True - always use CUDA graphs
            )

            sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=NUM_TOKENS,
            )

            # Warmup with CUDA graph compilation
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
                print(
                    f"  Run {i+1}: {tps:.1f} tok/s ({total_tokens} tokens in {elapsed:.2f}s)"
                )

            avg_time = sum(times) / len(times)
            avg_tokens = sum(total_tokens_list) / len(total_tokens_list)
            avg_tps = avg_tokens / avg_time

            results[label] = {
                "avg_time": avg_time,
                "avg_tps": avg_tps,
                "times": times,
                "cache_dtype": cache_dtype,
                "sample_output": outputs[0].outputs[0].text[:300],
            }

            print(f"\n{label} Average: {avg_tps:.1f} tok/s")
            print(f"Sample output: {outputs[0].outputs[0].text[:200]}...")

            # Cleanup
            del llm
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            time.sleep(2)  # Let GPU cool down

        except Exception as e:
            print(f"ERROR with {label}: {e}")
            import traceback

            traceback.print_exc()
            results[label] = {"error": str(e)}

    # Summary
    print("\n" + "=" * 70)
    print("BENCHMARK SUMMARY - BF16 vs FP8 vs NVFP4 (NO EAGER MODE)")
    print("=" * 70)

    baseline_tps = None
    for label, data in results.items():
        if "error" in data:
            print(f"{label}: FAILED - {data['error']}")
        else:
            tps = data["avg_tps"]
            if baseline_tps is None:
                baseline_tps = tps
                print(f"{label}: {tps:.1f} tok/s (baseline)")
            else:
                speedup = tps / baseline_tps
                print(f"{label}: {tps:.1f} tok/s ({speedup:.2f}x vs BF16)")

    # Quality check
    print("\n" + "=" * 70)
    print("QUALITY CHECK - Sample Outputs")
    print("=" * 70)
    for label, data in results.items():
        if "sample_output" in data:
            print(f"\n{label}:")
            print(f"  {data['sample_output'][:150]}...")

    return results


@app.local_entrypoint()
def main():
    results = benchmark_all_cache_types.remote()
    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    for label, data in results.items():
        if "error" in data:
            print(f"{label}: FAILED")
        else:
            print(f"{label}: {data['avg_tps']:.1f} tok/s")

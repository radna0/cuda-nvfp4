"""
Modal Benchmark: Fused NVFP4 vs FP8 Performance Comparison

Tests the new fused NVFP4 dequantization in TRITON_ATTN backend against FP8.
"""

import modal

app = modal.App("nvfp4-fused-benchmark")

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
    .add_local_dir(
        "/home/kojoe/CUDA_nvfp4/vllm_drift/vllm",
        remote_path="/root/vllm-drift-src",
        copy=True,
    )
    .run_commands(
        "cp -rfv /root/vllm-drift-src/* /usr/local/lib/python3.11/site-packages/vllm/"
    )
)


@app.function(
    gpu="H100",
    timeout=1800,
    image=vllm_image,
    env={
        "VLLM_ATTENTION_BACKEND": "TRITON_ATTN",
    },
)
def benchmark_nvfp4_vs_fp8():
    """Run performance benchmark comparing NVFP4 vs FP8."""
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
    import vllm
    from vllm import LLM, SamplingParams

    print(f"vLLM version: {vllm.__version__}")
    print(f"vLLM file: {vllm.__file__}")

    MODEL = "openai/gpt-oss-20b"
    PROMPT = "Explain the theory of relativity in simple terms."
    NUM_TOKENS = 256
    WARMUP_RUNS = 2
    BENCHMARK_RUNS = 5

    results = {}

    for cache_dtype in ["fp8", "nvfp4"]:
        print(f"\n{'='*60}")
        print(f"Testing: {cache_dtype.upper()}")
        print(f"{'='*60}")

        try:
            llm = LLM(
                model=MODEL,
                trust_remote_code=True,
                dtype="bfloat16",
                kv_cache_dtype=cache_dtype,
                max_model_len=4096,
                gpu_memory_utilization=0.8,
            )

            sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=NUM_TOKENS,
            )

            # Warmup
            print(f"Warming up ({WARMUP_RUNS} runs)...")
            for _ in range(WARMUP_RUNS):
                llm.generate([PROMPT], sampling_params)
            torch.cuda.synchronize()

            # Benchmark
            print(f"Benchmarking ({BENCHMARK_RUNS} runs)...")
            times = []
            for i in range(BENCHMARK_RUNS):
                torch.cuda.synchronize()
                start = time.perf_counter()
                outputs = llm.generate([PROMPT], sampling_params)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                times.append(elapsed)

                generated_tokens = len(outputs[0].outputs[0].token_ids)
                tps = generated_tokens / elapsed
                print(
                    f"  Run {i+1}: {tps:.1f} tok/s ({generated_tokens} tokens in {elapsed:.2f}s)"
                )

            avg_time = sum(times) / len(times)
            avg_tokens = NUM_TOKENS
            avg_tps = avg_tokens / avg_time

            results[cache_dtype] = {
                "avg_time": avg_time,
                "avg_tps": avg_tps,
                "times": times,
                "sample_output": outputs[0].outputs[0].text[:200],
            }

            print(f"\n{cache_dtype.upper()} Average: {avg_tps:.1f} tok/s")

            # Cleanup
            del llm
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"ERROR with {cache_dtype}: {e}")
            import traceback

            traceback.print_exc()
            results[cache_dtype] = {"error": str(e)}

    # Summary
    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)

    for dtype, data in results.items():
        if "error" in data:
            print(f"{dtype.upper()}: FAILED - {data['error']}")
        else:
            print(f"{dtype.upper()}: {data['avg_tps']:.1f} tok/s")
            print(f"  Sample: {data['sample_output'][:100]}...")

    if "fp8" in results and "nvfp4" in results:
        if "avg_tps" in results["fp8"] and "avg_tps" in results["nvfp4"]:
            speedup = results["nvfp4"]["avg_tps"] / results["fp8"]["avg_tps"]
            print(f"\nNVFP4 vs FP8 Speedup: {speedup:.2f}x")

    return results


@app.local_entrypoint()
def main():
    results = benchmark_nvfp4_vs_fp8.remote()
    print("\n" + "=" * 60)
    print("FINAL RESULTS (from local)")
    print("=" * 60)
    print(results)

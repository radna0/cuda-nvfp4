"""
Parallel benchmark script for NVFP4 KV cache on Modal H100
Separate functions for BF16, FP8, and NVFP4 - run in parallel!
"""

import modal
import time

app = modal.App("nvfp4-parallel-benchmark")
models_volume = modal.Volume.from_name("nvfp4-models", create_if_missing=True)

# Image with vLLM from local vllm_drift - include config folder!
vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .run_commands("pip install --upgrade pip")
    .run_commands(
        "pip install torch==2.9.0 torchvision torchaudio triton --extra-index-url https://download.pytorch.org/whl/cu128"
    )
    .run_commands(
        "pip install 'transformers>=4.57.1' numpy pandas datasets scipy sentencepiece protobuf msgspec"
    )
    .run_commands("pip install vllm==0.13.0")
    .add_local_dir(
        "/home/kojoe/CUDA_nvfp4/vllm_drift/vllm",
        remote_path="/root/vllm-drift-src",
        copy=True,
    )
)

MODEL_ID = "openai/gpt-oss-20b"


def _patch_vllm():
    """Patch vLLM with NVFP4 support including config."""
    import subprocess

    print("=" * 80)
    print("PATCHING VLLM WITH NVFP4 SUPPORT (including config)")
    print("=" * 80)
    subprocess.run(
        "cp -rf /root/vllm-drift-src/* /usr/local/lib/python3.11/site-packages/vllm/",
        shell=True,
        check=True,
    )
    # Verify config patched
    result = subprocess.run(
        "grep 'nvfp4' /usr/local/lib/python3.11/site-packages/vllm/config/cache.py",
        shell=True,
        capture_output=True,
        text=True,
    )
    if "nvfp4" in result.stdout:
        print("✓ NVFP4 found in CacheDType - patch successful!")
    else:
        print("✗ WARNING: NVFP4 not found in CacheDType after patching!")
    print("=" * 80)


@app.function(
    gpu="H100",
    volumes={"/models": models_volume},
    timeout=7200,
    image=vllm_image,
)
def benchmark_65k_decode(kv_cache_dtype: str = "auto"):
    """
    Run 65K context decode benchmark with extended context.
    Focus on decode throughput with batch size 8, generating at 65K context.
    """
    import gc
    import torch
    from pathlib import Path
    from huggingface_hub import snapshot_download

    _patch_vllm()

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    MODEL_PATH = f"/models/{MODEL_ID.replace('/', '--')}"

    if not Path(MODEL_PATH).exists():
        print(f"Downloading {MODEL_ID}...")
        snapshot_download(
            repo_id=MODEL_ID, local_dir=MODEL_PATH, local_dir_use_symlinks=False
        )

    # Create a LONG context prompt (~60K tokens) to fill context
    # The n-Norwegian math problem from reference.csv (ID: 86e8e5)
    MATH_PROBLEM = """Solve this complex mathematical problem:

Let n >= 6 be a positive integer. We call a positive integer n-Norwegian if it has three distinct positive divisors whose sum is equal to n. Let f(n) denote the smallest n-Norwegian positive integer. Let M=3^(2025!) and for a non-negative integer c define:

g(c) = (1/2025!) * floor((2025! * f(M+c)) / M)

We can write:
g(0) + g(4M) + g(1848374) + g(10162574) + g(265710644) + g(44636594) = p/q

where p and q are coprime positive integers. What is the remainder when p+q is divided by 99991?

Please solve this problem step by step, showing every detail of your mathematical reasoning. Consider all edge cases and prove your answer rigorously.

"""

    # Repeat to create ~60K context
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    base_tokens = len(tokenizer.encode(MATH_PROBLEM))
    repeat_count = (60000 // base_tokens) + 1
    LONG_PROMPT = MATH_PROBLEM * repeat_count

    # Verify we have enough context
    prompt_tokens = len(tokenizer.encode(LONG_PROMPT))
    print(f"Prompt token count: {prompt_tokens}")

    print(f"\n{'='*80}")
    print(f"65K DECODE BENCHMARK: kv_cache_dtype={kv_cache_dtype}")
    print(f"Prompt tokens: {prompt_tokens}")
    print(f"{'='*80}\n")

    batch_size = 8
    max_model_len = 65536
    max_tokens = 512  # Generate 512 tokens at 65K context

    try:
        llm = LLM(
            model=MODEL_PATH,
            trust_remote_code=True,
            kv_cache_dtype=kv_cache_dtype,
            max_model_len=max_model_len,
            gpu_memory_utilization=0.95,
            max_num_seqs=batch_size,
        )

        sampling_params = SamplingParams(temperature=0.7, max_tokens=max_tokens)

        # Create prompts - all with the long context
        prompts = [LONG_PROMPT] * batch_size

        # Warmup
        print("[Warmup] Running warmup...")
        _ = llm.generate(prompts[:1], sampling_params)

        # Benchmark decode
        print("[Benchmark] Running timed generation at 65K context...")
        start_time = time.perf_counter()
        outputs = llm.generate(prompts, sampling_params)
        end_time = time.perf_counter()

        total_tokens = sum(len(output.outputs[0].token_ids) for output in outputs)
        elapsed = end_time - start_time
        throughput = total_tokens / elapsed
        latency = (elapsed * 1000) / total_tokens

        result = {
            "kv_cache_dtype": kv_cache_dtype,
            "max_model_len": max_model_len,
            "prompt_tokens": prompt_tokens,
            "batch_size": batch_size,
            "max_tokens": max_tokens,
            "total_output_tokens": total_tokens,
            "elapsed_sec": elapsed,
            "throughput_tps": throughput,
            "latency_ms_per_token": latency,
            "success": True,
        }

        print(f"\n✅ RESULTS for {kv_cache_dtype} @ 65K context:")
        print(f"   Prompt tokens: {prompt_tokens}")
        print(f"   Decode throughput: {throughput:.2f} tokens/sec")
        print(f"   Decode latency: {latency:.2f} ms/token")
        print(f"   Total Time: {elapsed:.2f} sec")

        del llm
        gc.collect()
        torch.cuda.empty_cache()

        return result

    except Exception as e:
        import traceback

        print(f"❌ FAILED: {kv_cache_dtype} @ 65K - {e}")
        traceback.print_exc()
        return {"kv_cache_dtype": kv_cache_dtype, "error": str(e), "success": False}


@app.local_entrypoint()
def main(dtype: str = "auto"):
    """
    Run 65K decode benchmark.

    Usage:
        modal run modal/parallel_benchmark.py --dtype bf16   # BF16 65K decode
        modal run modal/parallel_benchmark.py --dtype fp8    # FP8 65K decode
        modal run modal/parallel_benchmark.py --dtype nvfp4  # NVFP4 65K decode
    """
    if dtype == "bf16":
        dtype = "auto"

    print(f"Starting 65K decode benchmark with kv_cache_dtype={dtype}")
    result = benchmark_65k_decode.remote(kv_cache_dtype=dtype)

    print(f"\n{'='*80}")
    print("FINAL RESULT")
    print("=" * 80)
    print(result)

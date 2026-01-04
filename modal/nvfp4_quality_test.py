"""
NVFP4 Quality Comparison Test
Compare outputs between BF16, FP8, and NVFP4 KV cache for same prompt
"""

import modal
import time

app = modal.App("nvfp4-quality-test")
models_volume = modal.Volume.from_name("nvfp4-models", create_if_missing=True)

# Image with vLLM from local vllm_drift
vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .run_commands("pip install --upgrade pip")
    .run_commands("pip install vllm==0.13.0")
    .run_commands(
        "pip install --upgrade torch triton --extra-index-url https://download.pytorch.org/whl/cu124"
    )
    .run_commands("python3 -c 'import triton; print(f\"TRITON VERSION: {triton.__version__}\")'")
    .run_commands(
        "pip install 'transformers>=4.57.1' numpy pandas datasets scipy sentencepiece protobuf msgspec"
    )

    # Patch vLLM at IMAGE BUILD TIME
    .add_local_dir(
        "/home/kojoe/CUDA_nvfp4/vllm_drift/vllm",
        remote_path="/root/vllm-drift-src",
        copy=True,
    )
    .run_commands(
        "cp -rf /root/vllm-drift-src/* /usr/local/lib/python3.11/site-packages/vllm/ && "
        "find /usr/local/lib/python3.11/site-packages/vllm -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true"
    )
)

MODEL_ID = "openai/gpt-oss-20b"

# Test question 92ba6a - use a clear reasoning prompt
TEST_PROMPT = """Question: What are the three laws of thermodynamics? Explain each law briefly and give a real-world example for each.

Answer:"""


@app.function(
    gpu="H100",
    volumes={"/models": models_volume},
    timeout=3600,
    image=vllm_image,
)
def test_quality_comparison():
    """
    Compare generation quality between BF16, FP8, and NVFP4 KV cache.
    """
    import gc
    import torch
    from vllm import LLM, SamplingParams

    model_path = f"/models/{MODEL_ID.replace('/', '--')}"

    results = {}

    # Common parameters
    sampling_params = SamplingParams(
        temperature=0.0,  # Greedy for reproducibility
        max_tokens=200,
    )

    # Test configurations
    configs = [
        {"name": "BF16", "kv_cache_dtype": "auto"},
        {"name": "FP8", "kv_cache_dtype": "fp8"},
        {"name": "NVFP4", "kv_cache_dtype": "nvfp4"},
    ]

    for config in configs:
        name = config["name"]
        kv_dtype = config["kv_cache_dtype"]

        print(f"\n{'='*80}")
        print(f"Testing: {name} (kv_cache_dtype={kv_dtype})")
        print(f"{'='*80}")

        try:
            # Initialize LLM
            llm = LLM(
                model=model_path,
                trust_remote_code=True,
                kv_cache_dtype=kv_dtype,
                max_model_len=8192,
                gpu_memory_utilization=0.85,
                max_num_seqs=1,
                disable_log_stats=True,
                enforce_eager=True,  # For NVFP4 compatibility
            )

            # Generate
            start = time.time()
            outputs = llm.generate([TEST_PROMPT], sampling_params)
            gen_time = time.time() - start

            generated_text = outputs[0].outputs[0].text
            num_tokens = len(outputs[0].outputs[0].token_ids)

            results[name] = {
                "kv_cache_dtype": kv_dtype,
                "generated_text": generated_text,
                "num_tokens": num_tokens,
                "generation_time": gen_time,
                "tokens_per_second": num_tokens / gen_time,
                "success": True,
            }

            print(f"\n✓ {name} SUCCESS")
            print(
                f"  Tokens: {num_tokens}, Time: {gen_time:.2f}s, Speed: {num_tokens/gen_time:.2f} tok/s"
            )
            print(f"\n--- Generated Text ---")
            print(generated_text)
            print(f"--- End ---\n")

            # Cleanup
            del llm
            gc.collect()
            torch.cuda.empty_cache()

        except Exception as e:
            import traceback

            traceback.print_exc()
            results[name] = {
                "kv_cache_dtype": kv_dtype,
                "error": str(e),
                "success": False,
            }
            print(f"\n❌ {name} FAILED: {e}")

    # Summary comparison
    print(f"\n{'='*80}")
    print("QUALITY COMPARISON SUMMARY")
    print(f"{'='*80}")

    print(f"\nPrompt: {TEST_PROMPT[:100]}...")

    for name, result in results.items():
        print(f"\n--- {name} ---")
        if result["success"]:
            print(f"Speed: {result['tokens_per_second']:.2f} tok/s")
            print(f"Output:\n{result['generated_text'][:500]}...")
        else:
            print(f"FAILED: {result.get('error', 'Unknown error')}")

    return results


@app.local_entrypoint()
def main():
    result = test_quality_comparison.remote()
    print(f"\n\nFinal Results: {result}")

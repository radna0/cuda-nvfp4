"""
4K Context Test for NVFP4 KV Cache on Modal H100
Quick validation of dequantization logic with smaller context
"""

import modal
import time

app = modal.App("nvfp4-4k-test")
models_volume = modal.Volume.from_name("nvfp4-models", create_if_missing=True)

# Image with vLLM from local vllm_drift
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


@app.function(
    gpu="H100",
    volumes={"/models": models_volume},
    timeout=3600,
    image=vllm_image,
)
def test_nvfp4_4k():
    """
    Run 4K context test with NVFP4 KV cache.
    """
    import gc
    import os
    import torch

    # Validate NVFP4 is in CacheDType before importing vLLM
    from vllm.config.cache import CacheDType
    from typing import get_args

    cache_dtypes = get_args(CacheDType)
    print(f"Available CacheDType values: {cache_dtypes}")

    nvfp4_supported = "nvfp4" in cache_dtypes
    print(
        f"✓ NVFP4 in CacheDType confirmed!"
        if nvfp4_supported
        else "✗ NVFP4 NOT in CacheDType!"
    )

    from vllm import LLM, SamplingParams

    # Create 4K token prompt
    print("\nGenerating 4K context prompt...")
    base_text = "The history of artificial intelligence began in antiquity, with myths, stories and rumors of artificial beings endowed with intelligence or consciousness by master craftsmen. "
    prompt = base_text * 50  # ~4K tokens

    from transformers import AutoTokenizer

    model_path = f"/models/{MODEL_ID.replace('/', '--')}"
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tokens = tokenizer.encode(prompt)
    prompt = tokenizer.decode(tokens[:4000])  # Exact 4K tokens
    print(f"Prompt tokens: {len(tokenizer.encode(prompt))}")

    print("\n" + "=" * 80)
    print("4K DECODE TEST: kv_cache_dtype=nvfp4")
    print("=" * 80 + "\n")

    try:
        # Initialize LLM with NVFP4 KV cache
        llm = LLM(
            model=model_path,
            trust_remote_code=True,
            kv_cache_dtype="nvfp4",
            max_model_len=8192,  # Small context
            gpu_memory_utilization=0.90,
            max_num_seqs=1,
            disable_log_stats=True,
            enforce_eager=True,  # Skip CudaGraph for NVFP4 (torch.unique not capturable)
        )


        # Test generation
        sampling_params = SamplingParams(
            temperature=0.7,
            top_p=0.9,
            max_tokens=20,
        )

        print("Running generation...")
        start_time = time.time()
        outputs = llm.generate([prompt], sampling_params)
        end_time = time.time()

        # Extract results
        generated_text = outputs[0].outputs[0].text
        num_output_tokens = len(outputs[0].outputs[0].token_ids)

        result = {
            "kv_cache_dtype": "nvfp4",
            "prompt_tokens": len(tokenizer.encode(prompt)),
            "generated_tokens": num_output_tokens,
            "generation_time": end_time - start_time,
            "generated_text_preview": generated_text[:200],
            "success": True,
        }

        print(f"\n✓ SUCCESS: NVFP4 KV cache working!")
        print(f"Generated {num_output_tokens} tokens in {end_time - start_time:.2f}s")
        print(f"Generated text: {generated_text[:200]}...")

        del llm
        gc.collect()
        torch.cuda.empty_cache()

    except Exception as e:
        import traceback

        traceback.print_exc()
        result = {
            "kv_cache_dtype": "nvfp4",
            "error": str(e),
            "success": False,
        }
        print(f"\n❌ FAILED: nvfp4 @ 4K - {e}")

    print("\n" + "=" * 80)
    print("FINAL RESULT")
    print("=" * 80)
    print(result)

    return result


@app.local_entrypoint()
def main():
    result = test_nvfp4_4k.remote()
    print(f"\nRemote result: {result}")

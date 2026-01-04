"""
NVFP4 Real Model Diagnostic
Tests with ACTUAL model weights to find where corruption occurs.

Previous diagnostic confirmed:
- ✓ NVFP4-to-FP8 mapping correct
- ✓ Scale dequantization correct
- ✓ tl.dot_scaled working
- ✓ KV cache layout correct
- ✓ Unified attention kernel works with synthetic data

This diagnostic tests the REAL model to find where it goes wrong.
"""

import os
import modal

MODEL = "/models/openai/gpt-oss-20b"
APP_NAME = "nvfp4-real-model-diagnostic"
VLLM_DRIFT_SRC = "/home/kojoe/CUDA_nvfp4/vllm_drift/vllm"
VLLM_NVFP4_SRC = "/home/kojoe/CUDA_nvfp4/vllm_nvfp4"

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
    timeout=1800,
    volumes={"/models": modal.Volume.from_name("gpt-oss-model-weights-ads-70439")},
    env={
        "VLLM_ATTENTION_BACKEND": "TRITON_ATTN",
        "HF_HUB_OFFLINE": "1",
    },
)
def run_real_model_diagnostic():
    import torch
    import shutil
    import os

    # Clear Triton cache
    triton_cache = os.path.expanduser("~/.triton/cache")
    if os.path.exists(triton_cache):
        print(f"Clearing Triton cache: {triton_cache}")
        shutil.rmtree(triton_cache)

    print("=" * 70)
    print("NVFP4 REAL MODEL DIAGNOSTIC")
    print("=" * 70)

    # =========================================================================
    # CHECKPOINT 1: Model loading with minimal tokens
    # =========================================================================
    print("\n[CHECKPOINT 1] Loading Real Model with NVFP4")

    from vllm import LLM, SamplingParams

    try:
        llm = LLM(
            model=MODEL,
            dtype="bfloat16",
            tensor_parallel_size=1,
            gpu_memory_utilization=0.90,
            max_model_len=512,  # Use small context to speed up loading
            enforce_eager=True,  # Disable CUDA graphs for debugging
            kv_cache_dtype="nvfp4",  # Enable NVFP4
        )
        print("  ✓ Model loaded successfully with NVFP4 KV cache")
    except Exception as e:
        print(f"  HALT: Model loading failed: {e}")
        raise

    # =========================================================================
    # CHECKPOINT 2: Single token generation to check attention
    # =========================================================================
    print("\n[CHECKPOINT 2] Single Token Generation Test")

    sampling_params = SamplingParams(
        temperature=0.0,  # Greedy for deterministic results
        max_tokens=1,  # Just generate 1 token
        ignore_eos=True,
    )

    test_prompt = "Hello"

    try:
        outputs = llm.generate([test_prompt], sampling_params)
        output_text = outputs[0].outputs[0].text
        print(f"  Input: '{test_prompt}'")
        print(f"  Output (1 token): '{output_text}'")

        # Check if output is garbage
        if output_text and not output_text.isascii():
            print(f"  WARNING: Non-ASCII output detected!")
        else:
            print("  ✓ Single token generation OK")
    except Exception as e:
        print(f"  HALT: Single token generation failed: {e}")
        raise

    # =========================================================================
    # CHECKPOINT 3: Short sequence generation
    # =========================================================================
    print("\n[CHECKPOINT 3] Short Sequence Generation (10 tokens)")

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=10,
        ignore_eos=True,
    )

    try:
        outputs = llm.generate([test_prompt], sampling_params)
        output_text = outputs[0].outputs[0].text
        print(f"  Input: '{test_prompt}'")
        print(f"  Output: '{output_text}'")

        # Check for repetition/garbage patterns
        words = output_text.split()
        if len(words) >= 3:
            unique_words = set(words)
            if len(unique_words) <= 2:
                print(f"  WARNING: Highly repetitive output detected!")
            else:
                print("  ✓ Output appears reasonable")
        else:
            print("  ✓ Short sequence generation OK")
    except Exception as e:
        print(f"  HALT: Short sequence generation failed: {e}")
        raise

    # =========================================================================
    # CHECKPOINT 4: Compare with BF16 baseline
    # =========================================================================
    print("\n[CHECKPOINT 4] Create BF16 Reference Output")

    # Reload model without NVFP4 for comparison
    del llm
    torch.cuda.empty_cache()

    try:
        llm_bf16 = LLM(
            model=MODEL,
            dtype="bfloat16",
            tensor_parallel_size=1,
            gpu_memory_utilization=0.90,
            max_model_len=512,
            enforce_eager=True,
            kv_cache_dtype="auto",  # BF16 KV cache
        )
        print("  ✓ BF16 model loaded")

        outputs_bf16 = llm_bf16.generate(
            [test_prompt],
            SamplingParams(temperature=0.0, max_tokens=10, ignore_eos=True),
        )
        bf16_output = outputs_bf16[0].outputs[0].text
        print(f"  BF16 Output: '{bf16_output}'")

        del llm_bf16
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"  BF16 comparison failed: {e}")
        bf16_output = None

    # =========================================================================
    # CHECKPOINT 5: Reload NVFP4 and longer generation
    # =========================================================================
    print("\n[CHECKPOINT 5] Reload NVFP4 and Generate 50 tokens")

    llm = LLM(
        model=MODEL,
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.90,
        max_model_len=512,
        enforce_eager=True,
        kv_cache_dtype="nvfp4",
    )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=50,
        ignore_eos=True,
    )

    outputs = llm.generate([test_prompt], sampling_params)
    nvfp4_output = outputs[0].outputs[0].text
    print(f"  NVFP4 Output (50 tokens): '{nvfp4_output}'")

    if bf16_output:
        print(f"\n  COMPARISON:")
        print(f"  BF16:  '{bf16_output[:100]}...'")
        print(f"  NVFP4: '{nvfp4_output[:100]}...'")

        # Check similarity
        bf16_words = set(bf16_output.lower().split())
        nvfp4_words = set(nvfp4_output.lower().split())
        if bf16_words and nvfp4_words:
            overlap = len(bf16_words & nvfp4_words) / max(
                len(bf16_words), len(nvfp4_words)
            )
            print(f"  Word overlap: {overlap:.1%}")
            if overlap < 0.2:
                print("  ⚠️ LOW OVERLAP - outputs are significantly different!")
            else:
                print("  ✓ Outputs have reasonable overlap")

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    print("\n" + "=" * 70)
    print("REAL MODEL DIAGNOSTIC COMPLETE")
    print("=" * 70)


@app.local_entrypoint()
def main():
    run_real_model_diagnostic.remote()

"""
NVFP4 Intermediate Value Validator
Dumps actual intermediate values from the Triton kernel to find exact corruption point.
"""

import os
import modal

MODEL = "/models/openai/gpt-oss-20b"
APP_NAME = "nvfp4-intermediate-validator"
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
def run_intermediate_validator():
    import torch
    import shutil
    import os
    import triton
    import triton.language as tl

    # Clear Triton cache
    triton_cache = os.path.expanduser("~/.triton/cache")
    if os.path.exists(triton_cache):
        print(f"Clearing Triton cache: {triton_cache}")
        shutil.rmtree(triton_cache)

    print("=" * 70)
    print("NVFP4 INTERMEDIATE VALUE VALIDATOR")
    print("=" * 70)

    # Test 1: Create a known KV cache and validate read matches write
    print("\n[TEST 1] KV Cache Round-Trip Validation")

    import vllm_nvfp4

    num_tokens = 4
    num_heads = 8
    head_size = 128
    block_size = 16
    num_blocks = 2
    packed_head_size = head_size // 2 + head_size // 16  # 64 + 8 = 72

    # Create simple test K/V tensors
    torch.manual_seed(42)
    # Use small values to ensure good quantization (range fits in E2M1)
    k = (
        torch.randn(
            num_tokens, num_heads, head_size, dtype=torch.bfloat16, device="cuda"
        )
        * 0.5
    )
    v = (
        torch.randn(
            num_tokens, num_heads, head_size, dtype=torch.bfloat16, device="cuda"
        )
        * 0.5
    )

    # Create empty caches
    k_cache = torch.zeros(
        num_blocks,
        block_size,
        num_heads,
        packed_head_size,
        dtype=torch.uint8,
        device="cuda",
    )
    v_cache = torch.zeros(
        num_blocks,
        block_size,
        num_heads,
        packed_head_size,
        dtype=torch.uint8,
        device="cuda",
    )

    # Slot mapping: tokens 0, 1, 2, 3 -> slots 0, 1, 2, 3
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device="cuda")

    print(f"  K shape: {k.shape}, dtype: {k.dtype}")
    print(f"  K_cache shape: {k_cache.shape}, dtype: {k_cache.dtype}")
    print(f"  Slot mapping: {slot_mapping.tolist()}")

    # Write to cache using vllm_nvfp4
    vllm_nvfp4.reshape_and_cache_nvfp4(k, v, k_cache, v_cache, slot_mapping)
    torch.cuda.synchronize()

    # Inspect what was written
    print("\n  Written to cache (token 0, head 0):")
    cache_slice = k_cache[0, 0, 0, :]  # block 0, position 0, head 0
    data_region = cache_slice[:64].tolist()
    scale_region = cache_slice[64:72].tolist()
    print(f"    Data[0:8] (packed nibbles): {data_region[:8]}")
    print(f"    Scales[0:8]: {scale_region}")

    # Decode what the values should be
    print("\n  Original K values (token 0, head 0, first 16):")
    original = k[0, 0, :16].float().cpu().tolist()
    print(f"    {[f'{x:.4f}' for x in original]}")

    # Compute expected scale
    max_val = max(abs(x) for x in original)
    expected_log = torch.tensor(max_val / 6.0).log2().ceil().item()
    expected_scale_u8 = int(expected_log + 127)
    print(f"    Expected max_val: {max_val:.4f}")
    print(f"    Expected scale: 2^{expected_log:.0f} = {2**expected_log:.4f}")
    print(f"    Expected scale_u8: {expected_scale_u8}")
    print(f"    Actual scale_u8 (group 0): {scale_region[0]}")

    # Test 2: Dequantize and compare
    print("\n[TEST 2] Dequantize and Compare")

    # Extract nibbles for first 16 elements
    decoded_vals = []
    for i in range(8):
        packed = data_region[i]
        lo_nibble = packed & 0x0F
        hi_nibble = (packed >> 4) & 0x0F

        # E2M1 LUT: [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        e2m1_lut = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

        lo_mag = lo_nibble & 0x07
        lo_sign = -1.0 if (lo_nibble & 0x08) else 1.0
        hi_mag = hi_nibble & 0x07
        hi_sign = -1.0 if (hi_nibble & 0x08) else 1.0

        lo_val = lo_sign * e2m1_lut[lo_mag] * (2.0 ** (scale_region[0] - 127))
        hi_val = hi_sign * e2m1_lut[hi_mag] * (2.0 ** (scale_region[0] - 127))

        decoded_vals.append(lo_val)
        decoded_vals.append(hi_val)

    print(f"  Original K[0:16]: {[f'{x:.4f}' for x in original]}")
    print(f"  Decoded K[0:16]:  {[f'{x:.4f}' for x in decoded_vals]}")

    # Compute error
    errors = [abs(o - d) for o, d in zip(original, decoded_vals)]
    rel_errors = [abs(o - d) / (abs(o) + 1e-6) for o, d in zip(original, decoded_vals)]
    print(f"  Abs errors: {[f'{e:.4f}' for e in errors]}")
    print(f"  Max abs error: {max(errors):.4f}")
    print(f"  Max rel error: {max(rel_errors):.2%}")

    if max(rel_errors) > 1.0:
        print("  ⚠️ HIGH ERROR - Potential quantization/dequantization bug!")
    else:
        print("  ✓ Quantization/dequantization errors within expected range")

    # Test 3: Now test the nvfp4_to_fp8_e4m3 function
    print("\n[TEST 3] nvfp4_to_fp8_e4m3 Nibble Mapping Validation")

    @triton.jit
    def nvfp4_to_fp8_e4m3(nibble):
        mag = nibble & 0x07
        is_neg = (nibble & 0x08) != 0
        bits = tl.where(
            mag == 0,
            0x00,
            tl.where(
                mag == 1,
                0x30,
                tl.where(
                    mag == 2,
                    0x38,
                    tl.where(
                        mag == 3,
                        0x3C,
                        tl.where(
                            mag == 4,
                            0x40,
                            tl.where(mag == 5, 0x44, tl.where(mag == 6, 0x48, 0x4C)),
                        ),
                    ),
                ),
            ),
        )
        bits = tl.where(is_neg, bits | 0x80, bits)
        return bits.to(tl.int8).to(tl.float8e4nv, bitcast=True)

    @triton.jit
    def test_nibble_kernel(out_ptr, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        nibble = offs.to(tl.uint8)
        fp8 = nvfp4_to_fp8_e4m3(nibble)
        tl.store(out_ptr + offs, fp8)

    out = torch.empty(16, dtype=torch.float8_e4m3fn, device="cuda")
    test_nibble_kernel[(1,)](out, BLOCK=16)

    expected = [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ]
    actual = out.float().cpu().tolist()

    print(f"  Expected FP8 values: {expected}")
    print(f"  Actual FP8 values:   {actual}")

    match = all(abs(e - a) < 0.01 for e, a in zip(expected, actual))
    if match:
        print("  ✓ nvfp4_to_fp8_e4m3 mapping is CORRECT")
    else:
        print("  ⚠️ nvfp4_to_fp8_e4m3 mapping is WRONG")

    # Test 4: Test actual attention computation
    print("\n[TEST 4] Attention Output Comparison (NVFP4 vs BF16)")

    from vllm import LLM, SamplingParams

    # Load with NVFP4
    llm_nvfp4 = LLM(
        model=MODEL,
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.85,
        max_model_len=256,
        enforce_eager=True,
        kv_cache_dtype="nvfp4",
    )

    test_prompt = "The capital of France is"

    params = SamplingParams(
        temperature=0.0,
        max_tokens=20,
        ignore_eos=True,
    )

    out_nvfp4 = llm_nvfp4.generate([test_prompt], params)[0].outputs[0].text
    print(f"  NVFP4 output: '{out_nvfp4}'")

    # Clean up
    del llm_nvfp4
    torch.cuda.empty_cache()

    # Load with BF16
    llm_bf16 = LLM(
        model=MODEL,
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.85,
        max_model_len=256,
        enforce_eager=True,
        kv_cache_dtype="auto",
    )

    out_bf16 = llm_bf16.generate([test_prompt], params)[0].outputs[0].text
    print(f"  BF16 output:  '{out_bf16}'")

    # Compare
    if out_bf16.lower().strip().startswith("paris"):
        if out_nvfp4.lower().strip().startswith("paris"):
            print("  ✓ Both outputs correct (mention Paris)")
        else:
            print(f"  ⚠️ NVFP4 output WRONG - should mention Paris")
    else:
        print("  (Could not validate - BF16 baseline doesn't mention Paris)")

    print("\n" + "=" * 70)
    print("INTERMEDIATE VALIDATION COMPLETE")
    print("=" * 70)


@app.local_entrypoint()
def main():
    run_intermediate_validator.remote()

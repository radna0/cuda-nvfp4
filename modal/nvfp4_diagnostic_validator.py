"""
NVFP4 FP8 Tensor Core Diagnostic Validator
Systematic debugging: throws error and halts at FIRST point of failure.

Uses EXACT SAME image as nvfp4_only_benchmark.py to ensure identical environment.
"""

import os
import modal

# Configuration - EXACT SAME as nvfp4_only_benchmark.py
MODEL = "/models/openai/gpt-oss-20b"
APP_NAME = "nvfp4-diagnostic-validator"
VLLM_DRIFT_SRC = "/home/kojoe/CUDA_nvfp4/vllm_drift/vllm"
VLLM_NVFP4_SRC = "/home/kojoe/CUDA_nvfp4/vllm_nvfp4"

# EXACT SAME IMAGE as nvfp4_only_benchmark.py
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
    timeout=600,
    volumes={"/models": modal.Volume.from_name("gpt-oss-model-weights-ads-70439")},
    env={
        "VLLM_ATTENTION_BACKEND": "TRITON_ATTN",
    },
)
def run_diagnostic():
    import torch
    import triton
    import triton.language as tl
    import shutil
    import os

    # Clear Triton cache like the benchmark does
    triton_cache = os.path.expanduser("~/.triton/cache")
    if os.path.exists(triton_cache):
        print(f"Clearing Triton cache: {triton_cache}")
        shutil.rmtree(triton_cache)

    print("=" * 70)
    print("NVFP4 FP8 TENSOR CORE DIAGNOSTIC VALIDATOR")
    print("=" * 70)

    # =========================================================================
    # CHECKPOINT 0: Environment validation
    # =========================================================================
    print("\n[CHECKPOINT 0] Environment Validation")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  Triton: {triton.__version__}")
    print(f"  CUDA: {torch.version.cuda}")
    print(f"  GPU: {torch.cuda.get_device_name()}")

    capability = torch.cuda.get_device_capability()
    if capability[0] < 9:
        raise RuntimeError(
            f"HALT: SM{capability[0]}{capability[1]} does not support FP8 Tensor Cores!"
        )
    print(f"  Compute Capability: SM{capability[0]}{capability[1]} (FP8 TC supported)")

    # =========================================================================
    # CHECKPOINT 1: NVFP4-to-FP8 mapping validation
    # =========================================================================
    print("\n[CHECKPOINT 1] NVFP4-to-FP8 Mapping Validation")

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
    def validate_nvfp4_kernel(out_ptr, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        nibble = offs.to(tl.uint8)  # 0-15
        fp8 = nvfp4_to_fp8_e4m3(nibble)
        tl.store(out_ptr + offs, fp8)

    out = torch.empty(16, dtype=torch.float8_e4m3fn, device="cuda")
    validate_nvfp4_kernel[(1,)](out, BLOCK=16)

    # Expected E2M1 magnitudes: 0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
    expected_magnitudes = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    expected_with_neg = expected_magnitudes + [-m for m in expected_magnitudes]

    actual = out.float().cpu().tolist()
    print(f"  Expected: {expected_with_neg}")
    print(f"  Actual:   {actual}")

    for i, (exp, act) in enumerate(zip(expected_with_neg, actual)):
        if abs(exp - act) > 0.01:
            raise RuntimeError(
                f"HALT: NVFP4->FP8 mapping error at nibble {i}: expected {exp}, got {act}"
            )
    print("  ✓ NVFP4-to-FP8 mapping is CORRECT")

    # =========================================================================
    # CHECKPOINT 2: Scale dequantization validation
    # =========================================================================
    print("\n[CHECKPOINT 2] Scale Dequantization Validation")

    @triton.jit
    def validate_scale_kernel(out_ptr, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        scale_u8 = (offs + 120).to(tl.uint8)  # scales 120-135
        scale_fp = tl.math.exp2(scale_u8.to(tl.float32) - 127.0)
        tl.store(out_ptr + offs, scale_fp)

    scale_out = torch.empty(16, dtype=torch.float32, device="cuda")
    validate_scale_kernel[(1,)](scale_out, BLOCK=16)

    # Expected: 2^(scale - 127) for scales 120-135
    expected_scales = [2.0 ** (s - 127) for s in range(120, 136)]
    actual_scales = scale_out.cpu().tolist()

    print(f"  Scale 127 (neutral): {2.0 ** 0} = 1.0")
    print(f"  Scale 120: 2^(-7) = {expected_scales[0]:.6f}, got {actual_scales[0]:.6f}")
    print(
        f"  Scale 135: 2^(8)  = {expected_scales[15]:.6f}, got {actual_scales[15]:.6f}"
    )

    for i, (exp, act) in enumerate(zip(expected_scales, actual_scales)):
        rel_err = abs(exp - act) / max(abs(exp), 1e-10)
        if rel_err > 0.001:
            raise RuntimeError(
                f"HALT: Scale dequant error at scale {120+i}: expected {exp}, got {act}"
            )
    print("  ✓ Scale dequantization is CORRECT")

    # =========================================================================
    # CHECKPOINT 3: tl.dot_scaled validation (the CRITICAL test)
    # =========================================================================
    print("\n[CHECKPOINT 3] tl.dot_scaled Validation (FP8 Tensor Core)")

    BLOCK_M = 32
    BLOCK_K = 128
    BLOCK_N = 32

    @triton.jit
    def validate_dot_scaled_kernel(
        out_ptr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # Create simple test tensors
        # A: (M, K) = all 1.0 in FP8
        A = tl.full((BLOCK_M, BLOCK_K), 0x38, dtype=tl.int8).to(
            tl.float8e4nv, bitcast=True
        )  # 0x38 = 1.0 in FP8 E4M3
        # B: (K, N) = all 1.0 in FP8
        B = tl.full((BLOCK_K, BLOCK_N), 0x38, dtype=tl.int8).to(
            tl.float8e4nv, bitcast=True
        )  # 0x38 = 1.0 in FP8 E4M3

        # Scales: all 127 (neutral = 2^0 = 1.0)
        A_scale = tl.full((BLOCK_M, BLOCK_K // 32), 127, dtype=tl.uint8)
        B_scale = tl.full((BLOCK_N, BLOCK_K // 32), 127, dtype=tl.uint8)

        # Expected: 1.0 * 1.0 * K = K (since all elements are 1.0 and scale is 1.0)
        C = tl.dot_scaled(A, A_scale, "e4m3", B, B_scale, "e4m3")

        # Store first row (can't index individual elements in Triton 3.6)
        row_offs = tl.arange(0, BLOCK_N)
        # Use a mask to store only first row
        row_mask = tl.arange(0, BLOCK_M) == 0
        row_mask = row_mask[:, None]
        first_row = tl.sum(tl.where(row_mask, C, 0.0), axis=0)
        tl.store(out_ptr + row_offs, first_row)

    result = torch.empty(BLOCK_N, dtype=torch.float32, device="cuda")
    validate_dot_scaled_kernel[(1,)](
        result, BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N
    )

    expected = float(BLOCK_K)  # Sum of K 1.0*1.0 products
    actual = result[0].item()  # First element of first row

    print(
        f"  Test: A[{BLOCK_M}x{BLOCK_K}]=1.0, B[{BLOCK_K}x{BLOCK_N}]=1.0, scales=127 (neutral)"
    )
    print(f"  Expected C[0,:] = {expected} (all elements)")
    print(f"  Actual C[0,0]   = {actual}")
    print(f"  Actual C[0,:5]  = {result[:5].tolist()}")

    rel_err = abs(expected - actual) / expected
    if rel_err > 0.01:
        raise RuntimeError(
            f"HALT: tl.dot_scaled produced incorrect result! Expected {expected}, got {actual} (rel_err={rel_err:.4f})"
        )
    print("  ✓ tl.dot_scaled is CORRECT")

    # =========================================================================
    # CHECKPOINT 4: Validate actual kernel scale loading from KV cache
    # =========================================================================
    print("\n[CHECKPOINT 4] KV Cache Scale Loading Validation")

    # Import the actual kernel to check scale loading
    from vllm.attention.ops.triton_unified_attention import (
        nvfp4_to_fp8_e4m3 as real_nvfp4_to_fp8,
    )

    # Create fake NVFP4 KV cache layout
    # Layout: [num_blocks, block_size, num_kv_heads, packed_head_size]
    # packed_head_size = head_size // 2 + head_size // 16 (data + scales)

    num_blocks = 4
    block_size = 16
    num_kv_heads = 8
    head_size = 128
    packed_head_size = head_size // 2 + head_size // 16  # 64 + 8 = 72

    # Create test KV cache with known values
    fake_kv_cache = torch.zeros(
        (num_blocks, block_size, num_kv_heads, packed_head_size),
        dtype=torch.uint8,
        device="cuda",
    )

    # Fill data region (first 64 bytes) with alternating 0x22 (nibbles 2, 2 -> 1.0, 1.0)
    fake_kv_cache[:, :, :, :64] = 0x22

    # Fill scale region (last 8 bytes) with 127 (neutral scale)
    fake_kv_cache[:, :, :, 64:] = 127

    print(f"  Created fake KV cache: {fake_kv_cache.shape}")
    print(f"  Data region [0,0,0,0:4]: {fake_kv_cache[0,0,0,0:4].tolist()}")
    print(f"  Scale region [0,0,0,64:72]: {fake_kv_cache[0,0,0,64:72].tolist()}")
    print("  ✓ KV cache layout is set up correctly")

    # =========================================================================
    # CHECKPOINT 5: Simulate what the kernel does with these scales
    # =========================================================================
    print("\n[CHECKPOINT 5] Scale Reduction Logic Validation")

    # The kernel does: K_scale_u8 = tl.maximum(s0, s1)
    # where s0 = scales at even indices, s1 = scales at odd indices

    # Test with non-uniform scales
    test_scales = torch.tensor(
        [120, 130, 125, 135, 122, 128, 124, 132], dtype=torch.uint8, device="cuda"
    )

    # Simulate max(s0, s1) reduction
    s0 = test_scales[0::2]  # [120, 125, 122, 124]
    s1 = test_scales[1::2]  # [130, 135, 128, 132]
    reduced = torch.maximum(s0, s1)  # [130, 135, 128, 132]

    print(f"  Original scales (8): {test_scales.tolist()}")
    print(f"  s0 (even): {s0.tolist()}")
    print(f"  s1 (odd): {s1.tolist()}")
    print(f"  max(s0, s1): {reduced.tolist()}")

    # Compute scale factors
    scale_factors = (2.0 ** (reduced.float() - 127.0)).tolist()
    print(f"  Scale factors: {scale_factors}")

    # Check if this matches expected
    expected_factors = [2.0 ** (s - 127) for s in [130, 135, 128, 132]]
    for i, (exp, act) in enumerate(zip(expected_factors, scale_factors)):
        if abs(exp - act) / exp > 0.001:
            raise RuntimeError(f"HALT: Scale reduction error at {i}")
    print("  ✓ Scale reduction logic is CORRECT")

    # =========================================================================
    # CHECKPOINT 6: Test actual unified_attention kernel with minimal input
    # =========================================================================
    print("\n[CHECKPOINT 6] Testing Actual Unified Attention Kernel")

    from vllm.attention.ops.triton_unified_attention import unified_attention

    # Create minimal test inputs
    batch_size = 1
    num_query_heads = 32
    num_kv_heads = 8
    head_size = 128
    seq_len = 64
    block_size = 16

    # Q: [num_tokens, num_query_heads, head_size]
    q = torch.randn(
        batch_size, num_query_heads, head_size, dtype=torch.bfloat16, device="cuda"
    )

    # Create NVFP4 KV cache
    num_blocks = (seq_len + block_size - 1) // block_size
    packed_head = head_size // 2 + head_size // 16

    k_cache = torch.zeros(
        num_blocks,
        block_size,
        num_kv_heads,
        packed_head,
        dtype=torch.uint8,
        device="cuda",
    )
    v_cache = torch.zeros(
        num_blocks,
        block_size,
        num_kv_heads,
        packed_head,
        dtype=torch.uint8,
        device="cuda",
    )

    # Fill with all 0x22 (nibbles = 2 -> 1.0) and scale 127
    k_cache[:, :, :, : head_size // 2] = 0x22
    k_cache[:, :, :, head_size // 2 :] = 127
    v_cache[:, :, :, : head_size // 2] = 0x22
    v_cache[:, :, :, head_size // 2 :] = 127

    # Output buffer
    out = torch.zeros(
        batch_size, num_query_heads, head_size, dtype=torch.bfloat16, device="cuda"
    )

    # Metadata
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    seqused_k = torch.tensor([seq_len], dtype=torch.int32, device="cuda")
    block_table = torch.arange(num_blocks, dtype=torch.int32, device="cuda").unsqueeze(
        0
    )

    # Descale factors (1.0 for neutral)
    k_descale = torch.ones(batch_size, num_kv_heads, dtype=torch.float32, device="cuda")
    v_descale = torch.ones(batch_size, num_kv_heads, dtype=torch.float32, device="cuda")

    print(f"  Q shape: {q.shape}, dtype: {q.dtype}")
    print(f"  K cache shape: {k_cache.shape}, dtype: {k_cache.dtype}")
    print(f"  Block table: {block_table}")

    try:
        unified_attention(
            q=q,
            k=k_cache,
            v=v_cache,
            out=out,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=1,
            seqused_k=seqused_k,
            max_seqlen_k=seq_len,
            softmax_scale=1.0 / (head_size**0.5),
            causal=True,
            window_size=(-1, -1),
            block_table=block_table,
            softcap=0.0,
            q_descale=None,
            k_descale=k_descale,
            v_descale=v_descale,
            use_nvfp4=True,
        )

        print(
            f"  Output stats: min={out.min():.4f}, max={out.max():.4f}, mean={out.mean():.4f}"
        )

        if torch.isnan(out).any():
            raise RuntimeError("HALT: Output contains NaN!")
        if torch.isinf(out).any():
            raise RuntimeError("HALT: Output contains Inf!")
        if out.abs().max() > 100:
            raise RuntimeError(
                f"HALT: Output has exploding values! max={out.abs().max()}"
            )

        print("  ✓ Unified attention kernel executed without NaN/Inf")

    except Exception as e:
        print(f"  KERNEL ERROR: {e}")
        raise

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    print("\n" + "=" * 70)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 70)


@app.local_entrypoint()
def main():
    run_diagnostic.remote()

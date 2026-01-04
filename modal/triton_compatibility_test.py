"""
Comprehensive Triton Feature Compatibility Test
Tests what operations are actually supported in Triton 3.5.0 JIT compilation
"""

import modal
import torch
import numpy as np

app = modal.App("triton-compatibility-test")

image = modal.Image.from_registry(
    "nvidia/cuda:12.8.0-devel-ubuntu24.04", add_python="3.11"
).pip_install(
    "torch==2.9.0",
    "triton==3.5.0",
    "--extra-index-url",
    "https://download.pytorch.org/whl/cu128",
)


@app.function(image=image, gpu="H100", timeout=600)
def test_triton_features():
    import triton
    import triton.language as tl

    print("=" * 80)
    print("TRITON COMPATIBILITY TEST SUITE")
    print("=" * 80)

    results = {}

    # Test 1: Basic slice indexing
    print("\n[TEST 1] Slice Indexing on RHS")
    try:

        @triton.jit
        def test_slice_rhs(x_ptr, out_ptr, N: tl.constexpr):
            idx = tl.program_id(0)
            x = tl.load(x_ptr + tl.arange(0, N))
            y = x[0:4]  # Slice on RHS
            tl.store(out_ptr + tl.arange(0, 4), y)

        x = torch.randn(16, device="cuda")
        out = torch.zeros(4, device="cuda")
        test_slice_rhs[(1,)](x, out, 16)
        results["slice_rhs"] = "PASS"
        print("✓ PASS: Slice indexing on RHS works")
    except Exception as e:
        results["slice_rhs"] = f"FAIL: {str(e)[:100]}"
        print(f"✗ FAIL: {str(e)[:100]}")

    # Test 2: Slice assignment on LHS
    print("\n[TEST 2] Slice Assignment on LHS")
    try:

        @triton.jit
        def test_slice_lhs(x_ptr, out_ptr, N: tl.constexpr):
            idx = tl.program_id(0)
            out = tl.zeros((N,), dtype=tl.float32)
            x = tl.load(x_ptr + tl.arange(0, 4))
            out[0:4] = x  # Slice on LHS
            tl.store(out_ptr + tl.arange(0, N), out)

        x = torch.randn(4, device="cuda")
        out = torch.zeros(16, device="cuda")
        test_slice_lhs[(1,)](x, out, 16)
        results["slice_lhs"] = "PASS"
        print("✓ PASS: Slice assignment on LHS works")
    except Exception as e:
        results["slice_lhs"] = f"FAIL: {str(e)[:100]}"
        print(f"✗ FAIL: {str(e)[:100]}")

    # Test 3: 2D slice indexing
    print("\n[TEST 3] 2D Slice Indexing")
    try:

        @triton.jit
        def test_2d_slice(x_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr):
            offs_m = tl.arange(0, M)
            offs_n = tl.arange(0, N)
            x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :])
            y = x[:, 0:4]  # 2D slice
            tl.store(out_ptr + offs_m[:, None] * 4 + tl.arange(0, 4)[None, :], y)

        x = torch.randn(8, 16, device="cuda")
        out = torch.zeros(8, 4, device="cuda")
        test_2d_slice[(1,)](x, out, 8, 16)
        results["2d_slice"] = "PASS"
        print("✓ PASS: 2D slice indexing works")
    except Exception as e:
        results["2d_slice"] = f"FAIL: {str(e)[:100]}"
        print(f"✗ FAIL: {str(e)[:100]}")

    # Test 4: tl.where with broadcasting
    print("\n[TEST 4] tl.where with Broadcasting")
    try:

        @triton.jit
        def test_where_broadcast(x_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr):
            offs_m = tl.arange(0, M)
            offs_n = tl.arange(0, N)
            mask = offs_n[None, :] < 8  # (1, N) -> (M, N)
            x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :])
            y = tl.where(mask, x, 0.0)
            tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], y)

        x = torch.randn(8, 16, device="cuda")
        out = torch.zeros(8, 16, device="cuda")
        test_where_broadcast[(1,)](x, out, 8, 16)
        results["where_broadcast"] = "PASS"
        print("✓ PASS: tl.where with broadcasting works")
    except Exception as e:
        results["where_broadcast"] = f"FAIL: {str(e)[:100]}"
        print(f"✗ FAIL: {str(e)[:100]}")

    # Test 5: Compile-time for loop with tl.where
    print("\n[TEST 5] Compile-time Loop with tl.where")
    try:

        @triton.jit
        def test_loop_where(x_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr):
            offs_m = tl.arange(0, M)
            offs_n = tl.arange(0, N)
            x = tl.load(x_ptr + offs_m[:, None] * 8 + tl.arange(0, 8)[None, :])
            result = tl.zeros((M, N), dtype=tl.float32)

            for i in range(8):  # Compile-time loop
                mask = (offs_n[None, :] // 16) == i
                val = x[:, i : i + 1]  # Extract column i
                result = tl.where(mask, val, result)

            tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result)

        x = torch.randn(32, 8, device="cuda")
        out = torch.zeros(32, 128, device="cuda")
        test_loop_where[(1,)](x, out, 32, 128)
        results["loop_where"] = "PASS"
        print("✓ PASS: Compile-time loop with tl.where works")
    except Exception as e:
        results["loop_where"] = f"FAIL: {str(e)[:100]}"
        print(f"✗ FAIL: {str(e)[:100]}")

    # Test 6: Element-wise operations and broadcasting
    print("\n[TEST 6] Element-wise Ops with Broadcasting")
    try:

        @triton.jit
        def test_elementwise(x_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr):
            offs_m = tl.arange(0, M)
            offs_n = tl.arange(0, N)
            x = tl.load(x_ptr + offs_m[:, None] * 8 + tl.arange(0, 8)[None, :])

            # Expand (M, 8) -> (M, N) by broadcasting
            scale_idx = offs_n // 16  # (N,)
            result = tl.zeros((M, N), dtype=tl.float32)

            # Manual broadcasting
            for i in range(8):
                mask = scale_idx[None, :] == i  # (1, N) -> (M, N)
                scale = x[:, i : i + 1]  # (M, 1)
                result = result + tl.where(mask, scale, 0.0)

            tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result)

        x = torch.randn(32, 8, device="cuda")
        out = torch.zeros(32, 128, device="cuda")
        test_elementwise[(1,)](x, out, 32, 128)
        results["elementwise"] = "PASS"
        print("✓ PASS: Element-wise ops with broadcasting works")
    except Exception as e:
        results["elementwise"] = f"FAIL: {str(e)[:100]}"
        print(f"✗ FAIL: {str(e)[:100]}")

    # Test 7: Integer indexing with tensor
    print("\n[TEST 7] Integer Tensor Indexing")
    try:

        @triton.jit
        def test_int_indexing(x_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr):
            offs_m = tl.arange(0, M)
            offs_n = tl.arange(0, N)
            x = tl.load(x_ptr + offs_m[:, None] * 8 + tl.arange(0, 8)[None, :])

            idx = offs_n // 16  # Integer tensor
            y = x[:, idx]  # Use tensor as index

            tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], y)

        x = torch.randn(32, 8, device="cuda")
        out = torch.zeros(32, 128, device="cuda")
        test_int_indexing[(1,)](x, out, 32, 128)
        results["int_indexing"] = "PASS"
        print("✓ PASS: Integer tensor indexing works")
    except Exception as e:
        results["int_indexing"] = f"FAIL: {str(e)[:100]}"
        print(f"✗ FAIL: {str(e)[:100]}")

    # Test 8: tl.broadcast_to
    print("\n[TEST 8] tl.broadcast_to")
    try:

        @triton.jit
        def test_broadcast_to(x_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr):
            offs_m = tl.arange(0, M)
            x = tl.load(x_ptr + offs_m * 8 + tl.arange(0, 8)[None, :])  # (M, 8)

            # Try to broadcast (M, 8) -> (M, 8, 16) -> (M, 128)
            x_expanded = tl.broadcast_to(x[:, :, None], (M, 8, 16))
            x_flat = tl.reshape(x_expanded, (M, 128))

            tl.store(
                out_ptr + offs_m[:, None] * 128 + tl.arange(0, 128)[None, :], x_flat
            )

        x = torch.randn(32, 8, device="cuda")
        out = torch.zeros(32, 128, device="cuda")
        test_broadcast_to[(1,)](x, out, 32, 128)
        results["broadcast_to"] = "PASS"
        print("✓ PASS: tl.broadcast_to works")
    except Exception as e:
        results["broadcast_to"] = f"FAIL: {str(e)[:100]}"
        print(f"✗ FAIL: {str(e)[:100]}")

    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    for test, result in results.items():
        status = "✓" if result == "PASS" else "✗"
        print(f"{status} {test:20s}: {result}")

    return results


@app.local_entrypoint()
def main():
    results = test_triton_features.remote()
    print("\n\nFinal Results:")
    for test, result in results.items():
        print(f"  {test}: {result}")

"""
Comprehensive Triton Feature Compatibility Test
Tests what operations are actually supported in Triton 3.5.0 JIT compilation
"""

import modal

app = modal.App("triton-compatibility-test")

image = modal.Image.from_registry(
    "nvidia/cuda:12.8.0-devel-ubuntu24.04", add_python="3.11"
).pip_install(
    "torch==2.9.0",
    "triton==3.5.0",
    extra_options="--extra-index-url https://download.pytorch.org/whl/cu128",
)


@app.function(image=image, gpu="H100", timeout=600)
def test_triton_features():
    import torch
    import triton
    import triton.language as tl

    print("=" * 80)
    print("TRITON 3.5.0 COMPATIBILITY TEST SUITE")
    print("=" * 80)

    results = {}

    # Test 1: Basic slice indexing on RHS
    print("\n[TEST 1] Slice Indexing on RHS (x[0:4])")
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
        print("✓ PASS")
    except Exception as e:
        results["slice_rhs"] = f"FAIL: {str(e)[:80]}"
        print(f"✗ FAIL: {str(e)[:80]}")

    # Test 2: Slice assignment on LHS
    print("\n[TEST 2] Slice Assignment on LHS (out[0:4] = x)")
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
        print("✓ PASS")
    except Exception as e:
        results["slice_lhs"] = f"FAIL: {str(e)[:80]}"
        print(f"✗ FAIL: {str(e)[:80]}")

    # Test 3: 2D slice with colon notation
    print("\n[TEST 3] 2D Slice (x[:, 0:4])")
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
        print("✓ PASS")
    except Exception as e:
        results["2d_slice"] = f"FAIL: {str(e)[:80]}"
        print(f"✗ FAIL: {str(e)[:80]}")

    # Test 4: Integer tensor indexing
    print("\n[TEST 4] Integer Tensor Indexing (x[:, idx])")
    try:

        @triton.jit
        def test_int_indexing(x_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr):
            offs_m = tl.arange(0, M)
            offs_n = tl.arange(0, N)
            x = tl.load(x_ptr + offs_m[:, None] * 8 + tl.arange(0, 8)[None, :])

            idx = offs_n // 16  # Integer tensor (N,)
            y = x[:, idx]  # Use tensor as index

            tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], y)

        x = torch.randn(32, 8, device="cuda")
        out = torch.zeros(32, 128, device="cuda")
        test_int_indexing[(1,)](x, out, 32, 128)
        results["int_indexing"] = "PASS"
        print("✓ PASS")
    except Exception as e:
        results["int_indexing"] = f"FAIL: {str(e)[:80]}"
        print(f"✗ FAIL: {str(e)[:80]}")

    # Test 5: tl.where with broadcasting
    print("\n[TEST 5] tl.where with Broadcasting")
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
        print("✓ PASS")
    except Exception as e:
        results["where_broadcast"] = f"FAIL: {str(e)[:80]}"
        print(f"✗ FAIL: {str(e)[:80]}")

    # Test 6: Compile-time loop with tl.where (THE SOLUTION)
    print("\n[TEST 6] Compile-time Loop + tl.where for Scale Expansion")
    try:

        @triton.jit
        def test_scale_expansion(
            scales_ptr,
            out_ptr,
            M: tl.constexpr,
            N: tl.constexpr,
            NUM_SCALES: tl.constexpr,
        ):
            offs_m = tl.arange(0, M)
            offs_n = tl.arange(0, N)

            # Load scales (M, NUM_SCALES)
            scales = tl.load(
                scales_ptr
                + offs_m[:, None] * NUM_SCALES
                + tl.arange(0, NUM_SCALES)[None, :]
            )

            # Expand to (M, N) where each scale covers N//NUM_SCALES elements
            scale_idx = offs_n // (N // NUM_SCALES)  # (N,)
            result = tl.zeros((M, N), dtype=tl.float32)

            for i in range(NUM_SCALES):  # Compile-time unrolling
                mask = scale_idx[None, :] == i  # (1, N) -> (M, N)
                scale_val = scales[:, i : i + 1]  # (M, 1)
                result = tl.where(mask, scale_val, result)

            tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result)

        scales = torch.randn(32, 8, device="cuda")
        out = torch.zeros(32, 128, device="cuda")
        test_scale_expansion[(1,)](scales, out, 32, 128, 8)
        results["scale_expansion"] = "PASS"
        print("✓ PASS - THIS IS THE CORRECT APPROACH!")
    except Exception as e:
        results["scale_expansion"] = f"FAIL: {str(e)[:80]}"
        print(f"✗ FAIL: {str(e)[:80]}")

    # Test 7: tl.broadcast_to + tl.reshape
    print("\n[TEST 7] tl.broadcast_to + tl.reshape")
    try:

        @triton.jit
        def test_broadcast_reshape(x_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr):
            offs_m = tl.arange(0, M)
            x = tl.load(
                x_ptr + offs_m[:, None] * 8 + tl.arange(0, 8)[None, :]
            )  # (M, 8)

            # Broadcast (M, 8) -> (M, 8, 16)
            x_expanded = tl.broadcast_to(x[:, :, None], (M, 8, 16))
            # Reshape to (M, 128)
            x_flat = tl.reshape(x_expanded, (M, 128))

            tl.store(
                out_ptr + offs_m[:, None] * 128 + tl.arange(0, 128)[None, :], x_flat
            )

        x = torch.randn(32, 8, device="cuda")
        out = torch.zeros(32, 128, device="cuda")
        test_broadcast_reshape[(1,)](x, out, 32, 128)
        results["broadcast_reshape"] = "PASS"
        print("✓ PASS")
    except Exception as e:
        results["broadcast_reshape"] = f"FAIL: {str(e)[:80]}"
        print(f"✗ FAIL: {str(e)[:80]}")

    # Test 8: Addition-based broadcasting
    print("\n[TEST 8] Addition-based Broadcasting")
    try:

        @triton.jit
        def test_add_broadcast(x_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr):
            offs_m = tl.arange(0, M)
            offs_n = tl.arange(0, N)
            x = tl.load(
                x_ptr + offs_m[:, None] * 8 + tl.arange(0, 8)[None, :]
            )  # (M, 8)

            # Use addition to broadcast
            scale_idx = offs_n // 16  # (N,)
            result = tl.zeros((M, N), dtype=tl.float32)

            for i in range(8):
                mask = scale_idx[None, :] == i
                scale = x[:, i : i + 1]  # (M, 1)
                # Accumulate instead of replace
                result = result + tl.where(mask, scale, 0.0)

            tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result)

        x = torch.randn(32, 8, device="cuda")
        out = torch.zeros(32, 128, device="cuda")
        test_add_broadcast[(1,)](x, out, 32, 128)
        results["add_broadcast"] = "PASS"
        print("✓ PASS")
    except Exception as e:
        results["add_broadcast"] = f"FAIL: {str(e)[:80]}"
        print(f"✗ FAIL: {str(e)[:80]}")

    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    passed = sum(1 for r in results.values() if r == "PASS")
    total = len(results)
    print(f"PASSED: {passed}/{total}")
    print()
    for test, result in results.items():
        status = "✓" if result == "PASS" else "✗"
        print(f"{status} {test:25s}: {result}")

    return results


@app.local_entrypoint()
def main():
    results = test_triton_features.remote()
    print("\n\n" + "=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)
    for test, result in results.items():
        print(f"  {test}: {result}")

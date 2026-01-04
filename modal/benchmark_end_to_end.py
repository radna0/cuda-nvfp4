"""
Modal script to build and test vllm_nvfp4 CUDA package on H100.
"""

import modal
import subprocess
import sys
import os

app = modal.App("vllm-nvfp4-build-test")

# CUDA development image with PyTorch and correct compilers
cuda_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu24.04",
        add_python="3.11",
    )
    .run_commands(
        "apt-get update && apt-get install -y build-essential ninja-build",
        "pip install torch==2.9.0 --extra-index-url https://download.pytorch.org/whl/cu128",
        "pip install pybind11 numpy ninja",
    )
    .add_local_dir("/home/kojoe/CUDA_nvfp4/vllm_nvfp4", remote_path="/root/vllm_nvfp4")
)


@app.function(gpu="H100", image=cuda_image, timeout=600)
def build_and_test():
    import torch

    os.chdir("/root/vllm_nvfp4")

    # Debug: List files
    print("Debug: Listing files in /root/vllm_nvfp4")
    subprocess.run(["ls", "-R", "/root/vllm_nvfp4"])

    # Ensure we use g++ instead of clang
    os.environ["CC"] = "gcc"
    os.environ["CXX"] = "g++"

    # Build the package
    print("=" * 60)
    print("Building vllm_nvfp4 CUDA extension...")
    print("=" * 60)

    # Use setup.py directly with verbose output to see compiler errors
    result = subprocess.run(
        [sys.executable, "setup.py", "build_ext", "--inplace", "--verbose"],
        capture_output=True,
        text=True,
        env={**os.environ, "CC": "gcc", "CXX": "g++"},
    )
    print(result.stdout)
    print(result.stderr)
    if result.returncode != 0:
        print("Build FAILED:")
        print(result.stderr)
        return {"status": "build_failed", "error": result.stderr}

    print("Build successful!")

    # Test the package
    print("\n" + "=" * 60)
    print("Testing vllm_nvfp4 dequantization...")
    print("=" * 60)

    # Add build directory to path
    sys.path.insert(0, "/root/vllm_nvfp4")

    try:
        from vllm_nvfp4 import dequant, dequant_reference

        print("Import successful!")
    except ImportError as e:
        print(f"Import failed: {e}")
        # Try to find the built .so file
        import glob

        so_files = glob.glob("/root/vllm_nvfp4/**/*.so", recursive=True)
        print(f"Found .so files: {so_files}")
        return {"status": "import_failed", "error": str(e)}

    # Create test data
    num_elements = 1024  # Must be divisible by 16 (scale granularity)
    num_bytes = num_elements // 2
    num_scales = num_elements // 16

    # Random packed data (each byte = 2 E2M1 elements)
    packed_data = torch.randint(0, 256, (num_bytes,), dtype=torch.uint8, device="cuda")

    # Random scales (FP8 E4M3 encoded as uint8, value 127 = scale 1.0)
    scales = torch.full((num_scales,), 127, dtype=torch.uint8, device="cuda")

    print(
        f"Test data: {num_elements} elements, {num_bytes} packed bytes, {num_scales} scales"
    )

    # Test CUDA kernel
    try:
        output_cuda = dequant(packed_data, scales, num_elements)
        print(f"CUDA output shape: {output_cuda.shape}, dtype: {output_cuda.dtype}")
        print(f"CUDA output sample: {output_cuda[:16].tolist()}")
    except Exception as e:
        print(f"CUDA dequant failed: {e}")
        import traceback

        traceback.print_exc()
        return {"status": "cuda_failed", "error": str(e)}

    # Test reference implementation
    try:
        output_ref = dequant_reference(packed_data, scales, num_elements)
        print(f"Reference output sample: {output_ref[:16].tolist()}")
    except Exception as e:
        print(f"Reference dequant failed: {e}")
        return {"status": "reference_failed", "error": str(e)}

    # Compare outputs
    max_diff = (output_cuda - output_ref).abs().max().item()
    print(f"\nMax difference between CUDA and reference: {max_diff}")

    if max_diff < 1e-5:
        print("SUCCESS: CUDA output matches reference!")
        status = "success"
    else:
        print("MISMATCH: CUDA and reference outputs differ!")
        status = "mismatch"

    # Run tests

    # Benchmark
    throughput_gb_best = 0.0

    print("\n" + "=" * 60)
    print("Benchmarking...")
    print("=" * 60)

    import time

    # Large test: 32M elements
    # Output: 32M * 4 bytes = 128 MB. Input: 16 MB. Total > 50MB (H100 L2).
    large_elements = 32 * 1024 * 1024  # 32M elements
    large_bytes = large_elements // 2
    large_scales = large_elements // 16
    large_packed = torch.randint(
        0, 256, (large_bytes,), dtype=torch.uint8, device="cuda"
    )
    large_scales_t = torch.full((large_scales,), 127, dtype=torch.uint8, device="cuda")

    # Simulated End-to-End Benchmark
    # Compare:
    # 1. Baseline: Software Dequant (Reference) + Attention
    # 2. Optimized: vllm_nvfp4 Dequant + Attention

    def run_e2e_benchmark():
        print("\n" + "=" * 60)
        print("Simulated End-to-End Attention Benchmark (NVFP4)")
        print("=" * 60)

        batch_size = 512
        seq_len = 2048
        num_heads = 32
        head_size = 128
        block_size = 16

        num_tokens = batch_size * seq_len
        num_blocks = (num_tokens + block_size - 1) // block_size

        # Setup Simulation Data
        print(
            f"Configuration: BS={batch_size}, SeqLen={seq_len}, Heads={num_heads}, HeadSize={head_size}"
        )
        print(f"Total Tokens: {num_tokens}, Total Blocks: {num_blocks}")

        # Create block table (linear for simplicity)
        # block_table: [batch_size, max_blocks]
        max_blocks_per_seq = (seq_len + block_size - 1) // block_size
        block_table = torch.arange(num_blocks, dtype=torch.int32, device="cuda").view(
            batch_size, max_blocks_per_seq
        )

        # Create Cache
        storage_size = 72  # 64 bytes data + 8 bytes scale
        try:
            cache = torch.randint(
                0,
                255,
                (num_blocks, block_size, num_heads, storage_size),
                dtype=torch.uint8,
                device="cuda",
            )
        except torch.cuda.OutOfMemoryError:
            print("OOM creating cache, reducing size...")
            batch_size = 8
            num_tokens = batch_size * seq_len
            num_blocks = (num_tokens + block_size - 1) // block_size
            max_blocks_per_seq = (seq_len + block_size - 1) // block_size
            block_table = torch.arange(
                num_blocks, dtype=torch.int32, device="cuda"
            ).view(batch_size, max_blocks_per_seq)
            cache = torch.randint(
                0,
                255,
                (num_blocks, block_size, num_heads, storage_size),
                dtype=torch.uint8,
                device="cuda",
            )

        strides = [cache.stride(0), cache.stride(1), cache.stride(2), cache.stride(3)]

        # Fake Q, K, V for attention checks
        q = torch.randn(
            batch_size, num_heads, head_size, dtype=torch.float16, device="cuda"
        )

        # 1. Baseline: Software Dequantization (Simulated with PyTorch)
        # We simulate the cost of reading and unpacking 8-bit to float in python/triton
        def baseline_step():
            # Simulate the "cost" of software unpacking (read + bit ops + LUT + scale)
            # This is a lower bound estimate of the Triton software path
            u8_data = cache[..., :64]
            scales = cache[..., 64:]

            # Simple unpacking simulation
            d0 = (u8_data & 0xF).to(torch.float16)
            d1 = (u8_data >> 4).to(torch.float16)
            s_expanded = scales.repeat_interleave(8, dim=-1).to(
                torch.float16
            )  # Approximate scale expansion

            res0 = d0 * s_expanded
            res1 = d1 * s_expanded
            return res0, res1

        # 2. Optimized: vllm_nvfp4 Dequant
        import vllm_nvfp4

        def optimized_step():
            return vllm_nvfp4.dequant_paged(
                cache,
                block_table,
                head_size,
                block_size,
                max_blocks_per_seq,
                strides,
                use_half=True,
            )

        # Run Benchmarks
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)

        # Baseline
        start_evt.record()
        for _ in range(100):
            baseline_step()
        end_evt.record()
        torch.cuda.synchronize()
        baseline_time = start_evt.elapsed_time(end_evt) / 100

        # Optimized
        start_evt.record()
        for _ in range(100):
            optimized_step()
        end_evt.record()
        torch.cuda.synchronize()
        opt_time = start_evt.elapsed_time(end_evt) / 100

        print(f"Baseline Dequant Estimation: {baseline_time:.3f} ms")
        print(f"Optimized Dequant Time:      {opt_time:.3f} ms")
        print(f"Speedup: {baseline_time / opt_time:.2f}x")

        # Projected Token Throughput (assuming Attention computation is constant)
        # Attn overhead ~ X ms. Total = Dequant + Attn.
        # If Attn takes 0.5ms (optimistic for FlashAttn on H100 with 64K context)
        # Actually for 2K context on H100, FlashAttn is extremely fast (<0.1ms).
        # So dequant is the bottleneck.

        return {"baseline_ms": baseline_time, "opt_ms": opt_time}

    res = run_e2e_benchmark()

    # Paged Dequant Test
    def test_paged():
        print("\n" + "=" * 60)
        print("Testing vllm_nvfp4 paged dequantization...")
        print("=" * 60)

        num_seqs = 2
        block_size = 16
        head_size = 128
        num_heads = 4
        max_blocks_per_seq = 2

        cu_seqlens = torch.tensor([0, 16, 32], dtype=torch.int32, device="cuda")
        seqlens = torch.tensor([16, 16], dtype=torch.int32, device="cuda")

        # block_table: seq0 -> block0, seq1 -> block1
        block_table = torch.tensor([[0, -1], [1, -1]], dtype=torch.int32, device="cuda")

        # storage size: head_size/2 (64) + head_size/16 (8) = 72
        storage_size = 72
        cache = torch.zeros(
            (2, block_size, num_heads, storage_size), dtype=torch.uint8, device="cuda"
        )

        # Fill data
        # Block 0, token 0, head 0: Byte 0 = 0x12 (E2M1: 2, 1)
        # Scale 0 (at byte 64) = 127 (scale 1.0)
        cache[0, 0, 0, 0] = 0x12
        cache[0, 0, 0, 64] = 127

        # Strides
        strides = [cache.stride(0), cache.stride(1), cache.stride(2), cache.stride(3)]

        import vllm_nvfp4

        output_paged = vllm_nvfp4.dequant_paged(
            cache, block_table, head_size, block_size, block_table.shape[1], strides
        )

        print(f"Paged output shape: {output_paged.shape}")
        # Expected: block 0, token 0, head 0, elements 0,1 should be 1.0, 0.5
        # Byte 0x12 -> val0 (2) -> LUT[2]=1.0, val1 (1) -> LUT[1]=0.5.

        sample = output_paged[0, 0, 0, :2].tolist()
        print(f"Paged output sample (block0, tok0, head0, el0-1): {sample}")

        expected = [1.0, 0.5]
        if sample == expected:
            print("SUCCESS: Paged dequant matches expected!")
        else:
            print(f"FAILURE: Expected {expected}, got {sample}")

    # Run tests
    test_paged()

    # Benchmark Function
    def run_benchmark(name, func, *args):
        # Warmup
        for _ in range(10):
            _ = func(*args)
        torch.cuda.synchronize()

        # Benchmark
        iterations = 1000
        start = time.perf_counter()
        for _ in range(iterations):
            _ = func(*args)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        # GB/s based on Output Size (Float32 = 4 bytes, Half = 2 bytes)
        is_half = (
            args[-2] if len(args) >= 3 and isinstance(args[-2], bool) else False
        )  # naive check
        bytes_per_el = 2 if is_half else 4

        throughput = (large_elements * bytes_per_el * iterations) / elapsed / 1e9
        print(
            f"{name}: {throughput:.2f} GB/s ({large_elements} elements, {iterations} iters)"
        )
        return throughput

    # 1. Scalar Float32
    run_benchmark(
        "Scalar F32",
        dequant,
        large_packed,
        large_scales_t,
        large_elements,
        False,
        False,
    )

    # 2. Vectorized Float32 (Auto vec16)
    t_vec = run_benchmark(
        "Vectorized F32",
        dequant,
        large_packed,
        large_scales_t,
        large_elements,
        False,
        True,
    )
    throughput_gb_best = max(throughput_gb_best, t_vec)

    # 3. Scalar Half
    try:
        run_benchmark(
            "Scalar Half",
            dequant,
            large_packed,
            large_scales_t,
            large_elements,
            True,
            False,
        )
    except Exception as e:
        print(f"Scalar Half failed: {e}")

    return {
        "status": status,
        "max_diff": max_diff,
        "throughput_gb": throughput_gb_best,
        "e2e_baseline_ms": res["baseline_ms"],
        "e2e_opt_ms": res["opt_ms"],
    }


if __name__ == "__main__":
    with app.run():
        result = build_and_test.remote()
        print("\n" + "=" * 60)
        print(f"Final result: {result}")
        print("=" * 60)

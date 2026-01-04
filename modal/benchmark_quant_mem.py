"""
Benchmark: KV Cache Quantization (BF16 vs FP8 vs NVFP4)
Simultaneously compares memory usage and throughput.
"""

import modal
import subprocess
import sys
import os

app = modal.App("vllm-nvfp4-quant-benchmark")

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
def benchmark_quant_variants():
    import torch
    import time

    os.chdir("/root/vllm_nvfp4")

    # Build package
    print("=" * 60)
    print("Building vllm_nvfp4 extension...")
    print("=" * 60)
    subprocess.run(
        [sys.executable, "setup.py", "build_ext", "--inplace", "--verbose"],
        check=True,
        env={**os.environ, "CC": "gcc", "CXX": "g++"},
    )

    sys.path.insert(0, "/root/vllm_nvfp4")
    try:
        import vllm_nvfp4

        print("vllm_nvfp4 imported successfully.")
    except ImportError as e:
        print(f"Import failed: {e}")
        return

    # Setup Benchmark Data
    batch_size = 512
    seq_len = 2048
    num_heads = 32
    head_size = 128
    block_size = 16

    num_tokens = (
        batch_size * seq_len // 4
    )  # Use smaller subset for cache fit if needed, or full
    # 512 * 2048 = 1M tokens.
    # Input size: 1M * 32 * 128 * 2(BF16) * 2(K+V) = 16GB input!
    # H100 has 80GB. It fits.

    print("\n" + "=" * 60)
    print("Benchmark Configuration")
    print("=" * 60)
    print(f"Tokens: {num_tokens} (from BS={batch_size}, Seq={seq_len//4})")
    print(f"Heads: {num_heads}, HeadDim: {head_size}")

    # Inputs (Linear)
    key = torch.randn(
        num_tokens, num_heads, head_size, dtype=torch.float16, device="cuda"
    )
    value = torch.randn(
        num_tokens, num_heads, head_size, dtype=torch.float16, device="cuda"
    )
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device="cuda")

    # Calculate Memory Footprint
    mem_bf16 = num_tokens * num_heads * head_size * 2 * 2  # K+V
    mem_fp8 = num_tokens * num_heads * head_size * 1 * 2
    mem_nvfp4 = num_tokens * num_heads * (head_size * 0.5 + head_size / 16) * 2

    print(f"Memory (K+V) for {num_tokens} tokens:")
    print(f"BF16:  {mem_bf16 / 1e9:.2f} GB")
    print(f"FP8:   {mem_fp8 / 1e9:.2f} GB")
    print(f"NVFP4: {mem_nvfp4 / 1e9:.2f} GB")
    print(f"Savings vs BF16: NVFP4 is {mem_bf16/mem_nvfp4:.2f}x smaller")

    # Outputs (Paged Caches)
    num_blocks = (num_tokens + block_size - 1) // block_size

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    # 1. BF16 Benchmark (Approx Copy Simulation)
    k_cache_bf16 = torch.empty(
        num_blocks, block_size, num_heads, head_size, dtype=torch.float16, device="cuda"
    )
    v_cache_bf16 = torch.empty(
        num_blocks, block_size, num_heads, head_size, dtype=torch.float16, device="cuda"
    )

    print("Benchmarking BF16 Copy...")
    start.record()
    for _ in range(100):
        k_cache_bf16.view(-1).copy_(key.view(-1))
        v_cache_bf16.view(-1).copy_(value.view(-1))
    end.record()
    torch.cuda.synchronize()
    ms_bf16 = start.elapsed_time(end) / 100

    bytes_rw_bf16 = (num_tokens * num_heads * head_size * 2 * 2) + (
        num_tokens * num_heads * head_size * 2 * 2
    )
    bw_bf16 = (bytes_rw_bf16 / 1e9) / (ms_bf16 / 1000)

    # 2. FP8 Benchmark (Cast + Write Simulation)
    print("Benchmarking FP8 Cast+Write...")
    # Simulate storage as uint8
    dummy_fp8_k = torch.empty(
        num_blocks, block_size, num_heads, head_size, dtype=torch.uint8, device="cuda"
    )
    dummy_fp8_v = torch.empty(
        num_blocks, block_size, num_heads, head_size, dtype=torch.uint8, device="cuda"
    )

    start.record()
    for _ in range(100):
        # PyTorch cast to uint8 (simulates fp8 cast cost roughly, usually fp8 cast is fast)
        k_u8 = key.to(torch.uint8)
        v_u8 = value.to(torch.uint8)
        dummy_fp8_k.view(-1).copy_(k_u8.view(-1))
        dummy_fp8_v.view(-1).copy_(v_u8.view(-1))
    end.record()
    torch.cuda.synchronize()
    ms_fp8 = start.elapsed_time(end) / 100

    bytes_rw_fp8 = (num_tokens * num_heads * head_size * 2 * 2) + (
        num_tokens * num_heads * head_size * 1 * 2
    )
    bw_fp8 = (bytes_rw_fp8 / 1e9) / (ms_fp8 / 1000)

    # 3. NVFP4 Benchmark
    packed_size = head_size // 2 + head_size // 16
    k_cache_nvfp4 = torch.empty(
        num_blocks, block_size, num_heads, packed_size, dtype=torch.uint8, device="cuda"
    )
    v_cache_nvfp4 = torch.empty(
        num_blocks, block_size, num_heads, packed_size, dtype=torch.uint8, device="cuda"
    )

    print("Benchmarking NVFP4 ReshapeAndCache...")
    start.record()
    for _ in range(20):
        vllm_nvfp4.reshape_and_cache(
            key, value, k_cache_nvfp4, v_cache_nvfp4, slot_mapping
        )
    end.record()
    torch.cuda.synchronize()
    ms_nvfp4 = start.elapsed_time(end) / 20

    bytes_rw_nvfp4 = (num_tokens * num_heads * head_size * 2 * 2) + (
        k_cache_nvfp4.numel() * 2
    )
    bw_nvfp4 = (bytes_rw_nvfp4 / 1e9) / (ms_nvfp4 / 1000)

    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS (1M Tokens, H100)")
    print("=" * 60)
    print(
        f"{'Format':<10} | {'Time (ms)':<10} | {'Backbone BW':<15} | {'Memory (GB)':<12} | {'Savings':<8}"
    )
    print("-" * 75)
    print(
        f"{'BF16':<10} | {ms_bf16:<10.3f} | {bw_bf16:<10.2f} GB/s | {mem_bf16/1e9:<10.2f}   | 1.0x"
    )
    print(
        f"{'FP8':<10}  | {ms_fp8:<10.3f} | {bw_fp8:<10.2f} GB/s | {mem_fp8/1e9:<10.2f}   | {mem_bf16/mem_fp8:.2f}x"
    )
    print(
        f"{'NVFP4':<10} | {ms_nvfp4:<10.3f} | {bw_nvfp4:<10.2f} GB/s | {mem_nvfp4/1e9:<10.2f}   | {mem_bf16/mem_nvfp4:.2f}x"
    )
    print("-" * 75)

    return {
        "ms_bf16": ms_bf16,
        "ms_fp8": ms_fp8,
        "ms_nvfp4": ms_nvfp4,
        "bw_nvfp4": bw_nvfp4,
    }


if __name__ == "__main__":
    with app.run():
        benchmark_quant_variants.remote()

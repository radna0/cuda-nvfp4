#!/usr/bin/env python3
"""
Calculate KV cache memory requirements for gpt-oss-20b on H100
with different cache dtypes: bf16, fp8, nvfp4
"""


def calculate_kv_cache_memory(
    num_layers: int,
    num_kv_heads: int,
    head_size: int,
    block_size: int,
    num_blocks: int,
    dtype_bytes: float,  # bytes per element
    dtype_name: str,
):
    """Calculate total KV cache memory in GB."""
    # Each block stores: [2 (K+V), block_size, num_kv_heads, head_size]
    elements_per_block = 2 * block_size * num_kv_heads * head_size
    bytes_per_block = elements_per_block * dtype_bytes
    total_bytes = num_layers * num_blocks * bytes_per_block
    total_gb = total_bytes / (1024**3)

    # Calculate tokens that can be cached
    tokens_per_block = block_size
    total_tokens = num_blocks * tokens_per_block

    return {
        "dtype": dtype_name,
        "bytes_per_element": dtype_bytes,
        "bytes_per_block": bytes_per_block,
        "total_gb": total_gb,
        "total_tokens": total_tokens,
        "tokens_per_gb": total_tokens / total_gb if total_gb > 0 else 0,
    }


def main():
    # gpt-oss-20b architecture (need to verify these)
    # Assuming GPT-3 style architecture scaled to 20B
    # Typical 20B model: ~40 layers, 64 heads, 128 dim per head

    # Conservative estimate based on typical 20B models
    num_layers = 44  # Will verify from actual config
    num_kv_heads = 8  # GQA with 8 KV heads (typical for modern 20B)
    head_size = 128

    # H100 has 80GB HBM
    h100_memory_gb = 80

    # Reserve memory for model weights (MXFP4 = ~0.5 bytes/param)
    model_params = 20e9  # 20B parameters
    model_memory_gb = (model_params * 0.5) / (1024**3)  # MXFP4 weights

    # Reserve for activations, overhead (conservative)
    overhead_gb = 10

    # Available for KV cache
    available_for_kv = h100_memory_gb - model_memory_gb - overhead_gb

    print("=" * 80)
    print("GPT-OSS-20B KV Cache Memory Analysis on H100 (80GB)")
    print("=" * 80)
    print(f"\nModel Parameters: {model_params/1e9:.1f}B")
    print(f"Model Memory (MXFP4): {model_memory_gb:.2f} GB")
    print(f"Overhead: {overhead_gb:.2f} GB")
    print(f"Available for KV Cache: {available_for_kv:.2f} GB")
    print(f"\nArchitecture:")
    print(f"  Layers: {num_layers}")
    print(f"  KV Heads: {num_kv_heads}")
    print(f"  Head Size: {head_size}")

    # Standard block size for vLLM
    block_size = 16

    print(f"\n{'='*80}")
    print("KV Cache Dtype Comparison")
    print(f"{'='*80}\n")

    # Calculate for different dtypes
    dtypes = [
        ("bf16", 2.0),
        ("fp8", 1.0),
        ("nvfp4", 0.5 + 1 / 16),  # 0.5 for packed data + 1/16 for fp8 scales
    ]

    results = []
    for dtype_name, bytes_per_elem in dtypes:
        # Calculate how many blocks fit in available memory
        elements_per_block = 2 * block_size * num_kv_heads * head_size
        bytes_per_block = elements_per_block * bytes_per_elem
        total_bytes_per_layer = bytes_per_block

        # Total bytes for all layers per block
        bytes_per_block_all_layers = total_bytes_per_layer * num_layers

        # How many blocks can we fit?
        num_blocks = int((available_for_kv * 1024**3) / bytes_per_block_all_layers)

        result = calculate_kv_cache_memory(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            block_size=block_size,
            num_blocks=num_blocks,
            dtype_bytes=bytes_per_elem,
            dtype_name=dtype_name,
        )
        results.append(result)

    # Print comparison table
    print(
        f"{'Dtype':<10} {'Bytes/Elem':<12} {'Blocks':<10} {'Tokens':<12} {'Memory (GB)':<15} {'Tokens/GB':<12}"
    )
    print("-" * 80)

    for i, (dtype_name, _) in enumerate(dtypes):
        r = results[i]
        num_blocks = int(
            (available_for_kv * 1024**3) / (r["bytes_per_block"] * num_layers)
        )
        total_tokens = num_blocks * block_size
        memory_used = r["total_gb"]

        print(
            f"{dtype_name:<10} {r['bytes_per_element']:<12.3f} {num_blocks:<10} {total_tokens:<12} {memory_used:<15.2f} {r['tokens_per_gb']:<12.0f}"
        )

    # Calculate improvements
    print(f"\n{'='*80}")
    print("Memory Savings vs BF16")
    print(f"{'='*80}\n")

    bf16_blocks = int(
        (available_for_kv * 1024**3) / (results[0]["bytes_per_block"] * num_layers)
    )

    for i, (dtype_name, _) in enumerate(dtypes[1:], 1):
        current_blocks = int(
            (available_for_kv * 1024**3) / (results[i]["bytes_per_block"] * num_layers)
        )
        improvement = (current_blocks / bf16_blocks - 1) * 100
        print(
            f"{dtype_name}: {improvement:+.1f}% more tokens cached ({current_blocks - bf16_blocks:+,} blocks)"
        )

    print(f"\n{'='*80}")
    print("NVFP4 Breakdown")
    print(f"{'='*80}\n")

    nvfp4_result = results[2]
    print(f"Packed Data: {head_size // 2} bytes (2 values per byte)")
    print(f"Block Scales: {head_size // 16} bytes (1 fp8 scale per 16 elements)")
    print(f"Total per head: {head_size // 2 + head_size // 16} bytes")
    print(
        f"Effective compression: {2.0 / nvfp4_result['bytes_per_element']:.2f}x vs BF16"
    )


if __name__ == "__main__":
    main()

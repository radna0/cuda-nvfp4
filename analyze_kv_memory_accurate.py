#!/usr/bin/env python3
"""
ACCURATE KV cache memory calculation for gpt-oss-20b on H100
Based on actual model architecture from OpenAI
"""


def calculate_kv_cache_memory(
    num_layers: int,
    num_kv_heads: int,
    head_size: int,
    block_size: int,
    num_blocks: int,
    dtype_bytes: float,
    dtype_name: str,
):
    """Calculate total KV cache memory in GB."""
    # Each block stores: [2 (K+V), block_size, num_kv_heads, head_size_effective]
    # For NVFP4: head_size_effective = head_size // 2 + head_size // 16
    elements_per_block = 2 * block_size * num_kv_heads * head_size
    bytes_per_block = elements_per_block * dtype_bytes
    total_bytes = num_layers * num_blocks * bytes_per_block
    total_gb = total_bytes / (1024**3)

    tokens_per_block = block_size
    total_tokens = num_blocks * tokens_per_block

    return {
        "dtype": dtype_name,
        "bytes_per_element": dtype_bytes,
        "bytes_per_block": bytes_per_block,
        "total_gb": total_gb,
        "total_tokens": total_tokens,
        "tokens_per_gb": total_tokens / total_gb if total_gb > 0 else 0,
        "num_blocks": num_blocks,
    }


def main():
    print("=" * 100)
    print("GPT-OSS-20B KV CACHE MEMORY ANALYSIS ON H100 (80GB HBM)")
    print("=" * 100)

    # ACTUAL gpt-oss-20b architecture from OpenAI
    num_layers = 24
    num_q_heads = 64  # Query heads
    num_kv_heads = 8  # KV heads (GQA)
    hidden_size = 2880
    head_size = hidden_size // num_q_heads  # 2880 / 64 = 45

    print(f"\n📊 MODEL ARCHITECTURE:")
    print(f"   Layers: {num_layers}")
    print(f"   Query Heads: {num_q_heads}")
    print(f"   KV Heads: {num_kv_heads} (GQA)")
    print(f"   Hidden Size: {hidden_size}")
    print(f"   Head Size: {head_size}")
    print(f"   Total Params: ~20.9B")
    print(f"   Active Params: ~3.6B (MoE with top-4 routing)")

    # H100 memory budget
    h100_memory_gb = 80

    # Model weights in MXFP4 (0.5 bytes per param for active params)
    # MoE models are sparse, so we only load active experts
    model_params_active = 3.6e9
    model_memory_gb = (model_params_active * 0.5) / (1024**3)

    # Activation memory (conservative estimate for batch inference)
    # For batch_size=8, max_tokens=512, hidden=2880
    batch_size = 8
    max_seq_len = 2048
    activation_memory_gb = (batch_size * max_seq_len * hidden_size * 4 * 2) / (
        1024**3
    )  # bf16 activations

    # System overhead
    overhead_gb = 5

    # Available for KV cache
    available_for_kv = (
        h100_memory_gb - model_memory_gb - activation_memory_gb - overhead_gb
    )

    print(f"\n💾 MEMORY BUDGET:")
    print(f"   H100 Total: {h100_memory_gb:.2f} GB")
    print(f"   Model Weights (MXFP4): {model_memory_gb:.2f} GB")
    print(f"   Activations (batch={batch_size}): {activation_memory_gb:.2f} GB")
    print(f"   System Overhead: {overhead_gb:.2f} GB")
    print(f"   ─────────────────────────────")
    print(f"   Available for KV Cache: {available_for_kv:.2f} GB")

    # vLLM block size
    block_size = 16

    print(f"\n{'='*100}")
    print("KV CACHE DTYPE COMPARISON")
    print(f"{'='*100}\n")

    # Calculate for different dtypes
    dtypes_config = [
        ("bf16", 2.0, "Standard BF16"),
        ("fp8", 1.0, "FP8 E4M3"),
        ("nvfp4", 0.5625, "NVFP4 (MXFP4 E2M1)"),  # 0.5 + 1/16 = 9/16
    ]

    results = []
    print(
        f"{'Dtype':<10} {'Description':<25} {'Bytes/Elem':<12} {'Blocks':<12} {'Tokens':<15} {'Memory (GB)':<15} {'Tokens/GB':<15}"
    )
    print("-" * 100)

    for dtype_name, bytes_per_elem, description in dtypes_config:
        # For NVFP4, the effective head size in cache is different
        if dtype_name == "nvfp4":
            # Packed layout: [data (head_size//2)] [scales (head_size//16)]
            effective_head_size = (
                head_size // 2 + head_size // 16
            )  # 45//2 + 45//16 = 22 + 2 = 24
            elements_per_block = 2 * block_size * num_kv_heads * effective_head_size
            bytes_per_block = elements_per_block * 1.0  # uint8
        else:
            elements_per_block = 2 * block_size * num_kv_heads * head_size
            bytes_per_block = elements_per_block * bytes_per_elem

        bytes_per_block_all_layers = bytes_per_block * num_layers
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

        total_tokens = num_blocks * block_size
        memory_used = (bytes_per_block_all_layers * num_blocks) / (1024**3)
        tokens_per_gb = total_tokens / memory_used if memory_used > 0 else 0

        print(
            f"{dtype_name:<10} {description:<25} {bytes_per_elem:<12.4f} {num_blocks:<12,} {total_tokens:<15,} {memory_used:<15.2f} {tokens_per_gb:<15,.0f}"
        )

        results.append(
            {
                "dtype": dtype_name,
                "num_blocks": num_blocks,
                "total_tokens": total_tokens,
                "memory_gb": memory_used,
                "bytes_per_elem": bytes_per_elem,
            }
        )

    # Calculate improvements
    print(f"\n{'='*100}")
    print("MEMORY SAVINGS & CAPACITY IMPROVEMENTS")
    print(f"{'='*100}\n")

    bf16_blocks = results[0]["num_blocks"]
    bf16_tokens = results[0]["total_tokens"]

    for i, r in enumerate(results[1:], 1):
        block_improvement = (r["num_blocks"] / bf16_blocks - 1) * 100
        token_improvement = (r["total_tokens"] / bf16_tokens - 1) * 100
        memory_saved = results[0]["memory_gb"] - r["memory_gb"]

        print(f"{r['dtype'].upper()} vs BF16:")
        print(
            f"   Capacity: {block_improvement:+.1f}% more blocks ({r['num_blocks'] - bf16_blocks:+,} blocks)"
        )
        print(
            f"   Tokens: {token_improvement:+.1f}% more tokens ({r['total_tokens'] - bf16_tokens:+,} tokens)"
        )
        print(f"   Memory Saved: {memory_saved:.2f} GB")
        print()

    print(f"{'='*100}")
    print("NVFP4 TECHNICAL BREAKDOWN")
    print(f"{'='*100}\n")

    print(f"Head Size: {head_size}")
    print(f"Packed Data: {head_size // 2} bytes (2 FP4 values per uint8 byte)")
    print(f"Block Scales: {head_size // 16} bytes (1 FP8 scale per 16 elements)")
    print(f"Effective Head Size in Cache: {head_size // 2 + head_size // 16} bytes")
    print(f"Compression Ratio: {2.0 / results[2]['bytes_per_elem']:.2f}x vs BF16")
    print(f"Compression Ratio: {1.0 / results[2]['bytes_per_elem']:.2f}x vs FP8")

    print(f"\n{'='*100}")
    print("PRACTICAL IMPLICATIONS")
    print(f"{'='*100}\n")

    print(f"With NVFP4 KV cache on H100:")
    print(f"   • Can cache {results[2]['total_tokens']:,} tokens")
    print(
        f"   • Supports {results[2]['total_tokens'] // batch_size:,} tokens per sequence (batch={batch_size})"
    )
    print(
        f"   • Context length: Up to {min(results[2]['total_tokens'] // batch_size, 128000):,} tokens"
    )
    print(
        f"   • Memory efficiency: {results[2]['total_tokens'] / results[2]['memory_gb']:,.0f} tokens/GB"
    )


if __name__ == "__main__":
    main()

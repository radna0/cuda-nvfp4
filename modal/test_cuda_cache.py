"""
Modal test to verify CUDA NVFP4 quantization cache layout on H100.
"""

import modal

VLLM_NVFP4_SRC = "/home/kojoe/CUDA_nvfp4/vllm_nvfp4"
VLLM_DRIFT_SRC = "/home/kojoe/CUDA_nvfp4/vllm_drift"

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
    .run_commands("pip install jupyter_client ipykernel huggingface_hub")
    .add_local_dir(
        VLLM_DRIFT_SRC,
        remote_path="/root/vllm-drift-repo",
        copy=True,
        ignore=[".git"],
    )
    .run_commands(
        "cp -rfv /root/vllm-drift-repo/vllm/* /usr/local/lib/python3.11/site-packages/vllm/ && "
        "find /usr/local/lib/python3.11/site-packages/vllm -name '__pycache__' -type d -exec rm -rf {} + && "
        "find /usr/local/lib/python3.11/site-packages/vllm -name '*.pyc' -delete && "
        "echo 'Copying vllm-drift v4 - AGGRESSIVE CLEANUP'"
    )
    .add_local_dir(
        VLLM_NVFP4_SRC,
        remote_path="/root/vllm_nvfp4",
        copy=True,
        ignore=[".git"],
    )
    .run_commands(
        "cd /root/vllm_nvfp4 && CC=clang CXX=clang++ python3 setup.py install"
    )
    .run_commands("echo 'Cache bust v6'")
)

app = modal.App("nvfp4-cache-test", image=image)


@app.function(gpu="H100", timeout=600)
def test_cuda_cache():
    import torch
    import vllm_nvfp4

    print("=" * 80)
    print("CUDA NVFP4 Cache Layout Test")
    print("=" * 80)

    # Test parameters
    num_tokens = 4
    num_heads = 2
    head_size = 128
    block_size = 16
    num_blocks = 1

    # Create input tensors with known values
    torch.manual_seed(42)
    key = torch.randn(
        num_tokens, num_heads, head_size, dtype=torch.bfloat16, device="cuda"
    )
    value = torch.randn(
        num_tokens, num_heads, head_size, dtype=torch.bfloat16, device="cuda"
    )

    # Create cache tensors
    packed_head_size = head_size // 2 + head_size // 16  # 64 + 8 = 72
    key_cache = torch.zeros(
        num_blocks,
        block_size,
        num_heads,
        packed_head_size,
        dtype=torch.uint8,
        device="cuda",
    )
    value_cache = torch.zeros(
        num_blocks,
        block_size,
        num_heads,
        packed_head_size,
        dtype=torch.uint8,
        device="cuda",
    )

    # Slot mapping
    slot_mapping = torch.arange(num_tokens, dtype=torch.long, device="cuda")

    print(f"\n{'='*80}")
    print("Test Setup")
    print(f"{'='*80}")
    print(f"Input key shape: {key.shape}")
    print(f"Key cache shape: {key_cache.shape}")
    print(f"Packed head size: {packed_head_size}")
    print(f"Cache strides: {key_cache.stride()}")

    # Call CUDA quantization
    print(f"\n{'='*80}")
    print("Calling CUDA Quantization")
    print(f"{'='*80}")
    vllm_nvfp4.reshape_and_cache(key, value, key_cache, value_cache, slot_mapping)
    torch.cuda.synchronize()
    print("✓ CUDA quantization completed")

    # Verify cache contents for first token, first head
    token_idx = 0
    head_idx = 0
    block_idx = token_idx // block_size
    block_offset = token_idx % block_size

    cache_data = key_cache[block_idx, block_offset, head_idx].cpu().numpy()

    print(f"\n{'='*80}")
    print(f"Cache Contents: Token {token_idx}, Head {head_idx}")
    print(f"{'='*80}")
    print(f"Block idx: {block_idx}, Block offset: {block_offset}")
    print(f"\nFirst 16 bytes (packed nibbles group 0):")
    for i in range(16):
        byte = cache_data[i]
        nibble_low = byte & 0x0F
        nibble_high = (byte >> 4) & 0x0F
        print(f"  [{i:2d}] 0x{byte:02x} -> nibbles [{nibble_low}, {nibble_high}]")

    print(f"\nScales (bytes 64-71):")
    for g in range(8):
        scale_byte = cache_data[64 + g]
        exponent = float(scale_byte) - 127.0
        scale_value = 2.0**exponent
        print(
            f"  Group {g} (elems {g*16}-{(g+1)*16-1}): byte={scale_byte:3d}, exp={exponent:5.1f}, scale={scale_value:.6e}"
        )

    # Show original values
    print(f"\n{'='*80}")
    print("Original Input Values (first 16 elements)")
    print(f"{'='*80}")
    orig_key = key[token_idx, head_idx, :16].cpu().float().numpy()
    for i in range(16):
        print(f"  [{i:2d}] {orig_key[i]:10.6f}")

    print(f"\n{'='*80}")
    print("Test Complete")
    print(f"{'='*80}")


@app.local_entrypoint()
def main():
    test_cuda_cache.remote()

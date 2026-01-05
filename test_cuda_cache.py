"""
Minimal test to verify CUDA NVFP4 quantization cache layout.
Tests that values written by CUDA can be read back correctly.
"""

import torch
import sys

sys.path.append("/home/kojoe/CUDA_nvfp4/vllm_nvfp4")

try:
    import vllm_nvfp4

    print("✓ vllm_nvfp4 module loaded")
except ImportError as e:
    print(f"✗ Failed to import vllm_nvfp4: {e}")
    sys.exit(1)

# Test parameters
num_tokens = 4
num_heads = 2
head_size = 128
block_size = 16
num_blocks = 1

# Create input tensors with known values
torch.manual_seed(42)
key = torch.randn(num_tokens, num_heads, head_size, dtype=torch.bfloat16, device="cuda")
value = torch.randn(
    num_tokens, num_heads, head_size, dtype=torch.bfloat16, device="cuda"
)

# Create cache tensors
# Layout: [num_blocks, block_size, num_heads, packed_head_size]
# packed_head_size = head_size/2 + head_size/32 = 64 + 4 = 68
packed_head_size = head_size // 2 + head_size // 32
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

# Slot mapping: map tokens to cache positions
slot_mapping = torch.arange(num_tokens, dtype=torch.long, device="cuda")

print(f"\n=== Test Setup ===")
print(f"Input key shape: {key.shape}")
print(f"Input value shape: {value.shape}")
print(f"Key cache shape: {key_cache.shape}")
print(f"Packed head size: {packed_head_size}")
print(f"Slot mapping: {slot_mapping}")

# Call CUDA quantization
print(f"\n=== Calling CUDA Quantization ===")
vllm_nvfp4.reshape_and_cache(key, value, key_cache, value_cache, slot_mapping)
torch.cuda.synchronize()
print("✓ CUDA quantization completed")

# Verify cache contents
print(f"\n=== Verifying Cache Contents ===")

# Check first token, first head
token_idx = 0
head_idx = 0
block_idx = token_idx // block_size
block_offset = token_idx % block_size

# Extract packed data for this token/head
cache_data = key_cache[block_idx, block_offset, head_idx].cpu().numpy()

print(f"\nToken {token_idx}, Head {head_idx}:")
print(f"  Block idx: {block_idx}, Block offset: {block_offset}")
print(f"  Cache data shape: {cache_data.shape}")
print(
    f"  First 16 bytes (packed nibbles g0): {[f'0x{b:02x}' for b in cache_data[:16]]}"
)
print(f"  Bytes 64-67 (scales): {[f'{b}' for b in cache_data[64:68]]}")

# Decode first group's nibbles
print(f"\n  Decoding first group (32 elements):")
for i in range(min(8, 16)):  # First 8 packed bytes = 16 nibbles
    byte = cache_data[i]
    nibble_low = byte & 0x0F
    nibble_high = (byte >> 4) & 0x0F
    print(f"    Byte {i}: 0x{byte:02x} -> nibbles [{nibble_low}, {nibble_high}]")

# Check scale value
scale_g0 = cache_data[64]
print(f"\n  Scale for group 0: {scale_g0} (exponent: {scale_g0 - 127})")
print(f"  Scale value: 2^{scale_g0 - 127} = {2**(scale_g0 - 127):.6f}")

# Verify original input values
print(f"\n=== Original Input Values (first 8 elements) ===")
orig_key = key[token_idx, head_idx, :8].cpu().float().numpy()
for i, val in enumerate(orig_key):
    print(f"  Element {i}: {val:.6f}")

print(f"\n=== Cache Stride Verification ===")
print(f"Key cache strides: {key_cache.stride()}")
print(f"  stride(0) [block]: {key_cache.stride(0)}")
print(f"  stride(1) [token in block]: {key_cache.stride(1)}")
print(f"  stride(2) [head]: {key_cache.stride(2)}")
print(f"  stride(3) [packed_dim]: {key_cache.stride(3)}")

print(f"\n=== Test Complete ===")

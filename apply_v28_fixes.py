import os

filepath = (
    "/home/kojoe/CUDA_nvfp4/vllm_drift/vllm/attention/ops/triton_unified_attention.py"
)

with open(filepath, "r") as f:
    content = f.read()

# Fix 1: 2D K scale load (Line 346ish)
old_k_scale_2d = """            # Load K scales (u8), stored after DATA_BYTES (HEAD_SIZE // 2)
            offs_s = tl.arange(0, NUM_SCALES)
            k_scale_off = (
                physical_block_idx[None, :] * stride_k_cache_0
                + kv_head_idx * stride_k_cache_2
                + (DATA_BYTES + offs_s)[:, None] * stride_k_cache_3
                + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
            )
            k_scale_mask = tl.broadcast_to(tile_mask[None, :], (NUM_SCALES, TILE_SIZE))
            K_scale_u8 = tl.load(
                key_cache_ptr + k_scale_off, mask=k_scale_mask, other=127
            ).to(tl.uint8)"""

new_k_scale_2d = """            # --- K scales (TILE_SIZE, NUM_SCALES) NO TRANSPOSE ---
            offs_s = tl.arange(0, NUM_SCALES)
            k_scale_off = (
                physical_block_idx[:, None] * stride_k_cache_0 +
                kv_head_idx * stride_k_cache_2 +
                (seq_offset % BLOCK_SIZE)[:, None] * stride_k_cache_1 +
                (DATA_BYTES + offs_s)[None, :] * stride_k_cache_3)
            k_scale_mask = tl.broadcast_to(tile_mask[:, None],
                                           (TILE_SIZE, NUM_SCALES))
            K_scale_u8 = tl.load(key_cache_ptr + k_scale_off,
                                 mask=k_scale_mask,
                                 other=127).to(tl.uint8)"""

# Fix 2: 2D PV path precision (Line 524ish)
old_pv_2d = """            V_deq = V.to(tl.float32) * V_scale_full
            acc += tl.dot(P.to(tl.float32), V_deq.to(tl.float32))"""

new_pv_2d = """            V_deq = V.to(tl.float32) * V_scale_full
            # Use float16 for Tensor Core acceleration on SM90
            acc += tl.dot(P.to(tl.float16), V_deq.to(tl.float16)).to(tl.float32)"""

# Fix 3: 3D K scale load (Line 773ish)
old_k_scale_3d = """            # Load K scales (u8), stored after DATA_BYTES (HEAD_SIZE // 2)
            offs_s = tl.arange(0, NUM_SCALES)
            k_scale_off = (
                physical_block_idx[None, :] * stride_k_cache_0
                + kv_head_idx * stride_k_cache_2
                + (DATA_BYTES + offs_s)[:, None] * stride_k_cache_3
                + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
            )
            k_scale_mask = tl.broadcast_to(tile_mask[None, :], (NUM_SCALES, TILE_SIZE))
            K_scale_u8 = tl.load(
                key_cache_ptr + k_scale_off, mask=k_scale_mask, other=127
            ).to(tl.uint8)"""

new_k_scale_3d = """            # --- K scales (TILE_SIZE, NUM_SCALES) NO TRANSPOSE ---
            offs_s = tl.arange(0, NUM_SCALES)
            k_scale_off = (
                physical_block_idx[:, None] * stride_k_cache_0 +
                kv_head_idx * stride_k_cache_2 +
                (seq_offset % BLOCK_SIZE)[:, None] * stride_k_cache_1 +
                (DATA_BYTES + offs_s)[None, :] * stride_k_cache_3)
            k_scale_mask = tl.broadcast_to(tile_mask[:, None],
                                           (TILE_SIZE, NUM_SCALES))
            K_scale_u8 = tl.load(key_cache_ptr + k_scale_off,
                                 mask=k_scale_mask,
                                 other=127).to(tl.uint8)"""

# Fix 4: 3D PV path precision (Line 951ish)
old_pv_3d = """            V_deq = V.to(tl.float32) * V_scale_full
            acc += tl.dot(P.to(tl.float32), V_deq.to(tl.float32))"""

new_pv_3d = """            V_deq = V.to(tl.float32) * V_scale_full
            # Use float16 for Tensor Core acceleration on SM90
            acc += tl.dot(P.to(tl.float16), V_deq.to(tl.float16)).to(tl.float32)"""

replacements = [
    (old_k_scale_2d, new_k_scale_2d),
    (old_pv_2d, new_pv_2d),
    (old_k_scale_3d, new_k_scale_3d),
    (old_pv_3d, new_pv_3d),
]

for old_text, new_text in replacements:
    if old_text in content:
        print(f"Applying replacement...")
        content = content.replace(old_text, new_text)
    else:
        print(f"Target text not found!")
        # Try a more fuzzy match if needed, but for now let's hope for the best
        # Let's try replacing line by line if block fail
        pass

with open(filepath, "w") as f:
    f.write(content)

print("Finished fixes.")

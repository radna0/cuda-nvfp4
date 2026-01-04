import os

filepath = (
    "/home/kojoe/CUDA_nvfp4/vllm_drift/vllm/attention/ops/triton_unified_attention.py"
)
with open(filepath, "r") as f:
    content = f.read()

k_block = """        # K : (HEAD_SIZE, TILE_SIZE)
        K_load = tl.load(
            key_cache_ptr + k_offset,
            mask=dim_mask[:, None] & tile_mask[None, :],
            other=0.0,
        )

        if K_load.dtype.is_fp8():
            if Q.dtype.is_fp8():
                K = K_load
            else:
                K = (K_load.to(tl.float32) * tl.load(k_scale)).to(Q.dtype)
        else:
            K = K_load"""

k_replacement = """        # K : (HEAD_SIZE, TILE_SIZE)
        K_load = tl.load(
            key_cache_ptr + k_offset,
            mask=dim_mask[:, None] & tile_mask[None, :],
            other=0.0,
        )

        if USE_NVFP4:
            # Load packed data and scales
            DATA_SIZE: tl.constexpr = HEAD_SIZE // 2
            
            # 1. Load Data bits
            offs_dp = tl.arange(0, DATA_SIZE)
            k_off_data = (
                physical_block_idx[None, :] * stride_k_cache_0
                + kv_head_idx * stride_k_cache_2
                + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
                + offs_dp[:, None]
            )
            K_packed = tl.load(key_cache_ptr + k_off_data, mask=tile_mask[None, :], other=0)
            
            # 2. Unpack bits (2 values per byte)
            k_low = K_packed & 0xF
            k_high = (K_packed >> 4) & 0xF
            
            di = tl.arange(0, HEAD_SIZE)
            k_bits = tl.where((di[:, None] % 2) == 0, 
                              tl.broadcast_to(k_low, [DATA_SIZE, TILE_SIZE])[di[:, None] // 2, :],
                              tl.broadcast_to(k_high, [DATA_SIZE, TILE_SIZE])[di[:, None] // 2, :])
            
            # 3. Lookup dequantized values
            lookup = tl.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 
                                -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=tl.float32)
            K_unscaled = tl.load(lookup + k_bits.to(tl.int32))
            
            # 4. Load & Apply Scales
            offs_ds = tl.arange(0, HEAD_SIZE // 16)
            k_off_scale = (
                physical_block_idx[None, :] * stride_k_cache_0
                + kv_head_idx * stride_k_cache_2
                + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
                + (DATA_SIZE + offs_ds)[:, None]
            )
            K_scale_bits = tl.load(key_cache_ptr + k_off_scale, mask=tile_mask[None, :], other=0)
            K_scale = K_scale_bits.to(tl.float8_e4m3fn, bitcast=True).to(tl.float32)
            
            K_scale_exp = tl.broadcast_to(K_scale, [HEAD_SIZE // 16, TILE_SIZE])[di[:, None] // 16, :]
            K = (K_unscaled * K_scale_exp).to(Q.dtype)

        elif K_load.dtype.is_fp8():
            if Q.dtype.is_fp8():
                K = K_load
            else:
                K = (K_load.to(tl.float32) * tl.load(k_scale)).to(Q.dtype)
        else:
            K = K_load"""

v_block = """        # V : (TILE_SIZE, HEAD_SIZE)
        V_load = tl.load(
            value_cache_ptr + v_offset,
            mask=dim_mask[None, :] & tile_mask[:, None],
            other=0.0,
        )

        if V_load.dtype.is_fp8():
            if Q.dtype.is_fp8():
                V = V_load
            else:
                V = (V_load.to(tl.float32) * tl.load(v_scale)).to(Q.dtype)
        else:
            V = V_load"""

v_replacement = """        # V : (TILE_SIZE, HEAD_SIZE)
        V_load = tl.load(
            value_cache_ptr + v_offset,
            mask=dim_mask[None, :] & tile_mask[:, None],
            other=0.0,
        )

        if USE_NVFP4:
            DATA_SIZE: tl.constexpr = HEAD_SIZE // 2
            
            # 1. Load Data
            offs_dp = tl.arange(0, DATA_SIZE)
            v_off_data = (
                physical_block_idx[:, None] * stride_v_cache_0
                + kv_head_idx * stride_v_cache_2
                + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
                + offs_dp[None, :]
            )
            V_packed = tl.load(value_cache_ptr + v_off_data, mask=tile_mask[:, None], other=0)
            
            # 2. Unpack
            v_low = V_packed & 0xF
            v_high = (V_packed >> 4) & 0xF
            
            di = tl.arange(0, HEAD_SIZE)
            v_bits = tl.where((di[None, :] % 2) == 0,
                              tl.broadcast_to(v_low, [TILE_SIZE, DATA_SIZE])[:, di[None, :] // 2],
                              tl.broadcast_to(v_high, [TILE_SIZE, DATA_SIZE])[:, di[None, :] // 2])
            
            # 3. Lookup
            lookup = tl.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 
                                -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=tl.float32)
            V_unscaled = tl.load(lookup + v_bits.to(tl.int32))
            
            # 4. Load Scale
            offs_ds = tl.arange(0, HEAD_SIZE // 16)
            v_off_scale = (
                physical_block_idx[:, None] * stride_v_cache_0
                + kv_head_idx * stride_v_cache_2
                + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
                + (DATA_SIZE + offs_ds)[None, :]
            )
            V_scale_bits = tl.load(value_cache_ptr + v_off_scale, mask=tile_mask[:, None], other=0)
            V_scale = V_scale_bits.to(tl.float8_e4m3fn, bitcast=True).to(tl.float32)
            
            V_scale_exp = tl.broadcast_to(V_scale, [TILE_SIZE, HEAD_SIZE // 16])[:, di[None, :] // 16]
            V = (V_unscaled * V_scale_exp).to(Q.dtype)

        elif V_load.dtype.is_fp8():
            if Q.dtype.is_fp8():
                V = V_load
            else:
                V = (V_load.to(tl.float32) * tl.load(v_scale)).to(Q.dtype)
        else:
            V = V_load"""

# Replace ALL occurrences (2D and 3D)
content = content.replace(k_block, k_replacement)
content = content.replace(v_block, v_replacement)

with open(filepath, "w") as f:
    f.write(content)
print("Done")

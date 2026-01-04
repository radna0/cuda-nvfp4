import modal

# Image configuration matching the benchmark
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu24.04", add_python="3.11")
    .apt_install("git", "build-essential", "clang", "python3-dev")
    .run_commands(
        "pip install torch==2.9.0 numpy --extra-index-url https://download.pytorch.org/whl/cu128"
    )
    .run_commands("pip install pybind11 cmake ninja")
    .run_commands("pip install -v 'git+https://github.com/triton-lang/triton.git@main'")
)
app = modal.App("nvfp4-validator", image=image)


@app.function(gpu="H100")
def test_correctness():
    import torch
    import triton
    import triton.language as tl
    import numpy as np

    @triton.jit
    def cdiv_fn(x, y):
        return (x + y - 1) // y

    @triton.jit
    def nvfp4_to_fp8_e4m3(nibble):
        mag = nibble & 0x07
        is_neg = (nibble & 0x08) != 0
        bits = tl.where(
            mag == 0,
            0x00,
            tl.where(
                mag == 1,
                0x30,
                tl.where(
                    mag == 2,
                    0x38,
                    tl.where(
                        mag == 3,
                        0x3C,
                        tl.where(
                            mag == 4,
                            0x40,
                            tl.where(mag == 5, 0x44, tl.where(mag == 6, 0x48, 0x4C)),
                        ),
                    ),
                ),
            ),
        )
        bits = tl.where(is_neg, bits | 0x80, bits)
        return bits.to(tl.int8).to(tl.float8e4nv, bitcast=True)

    @triton.jit
    def find_seq_idx(
        query_start_len_ptr,
        target_idx,
        num_seqs,
        BLOCK_Q: tl.constexpr,
        use_q_block_mode: tl.constexpr,
    ):
        left: tl.int32 = 0
        right = num_seqs
        while left < right:
            mid = (left + right) // 2
            val = tl.load(query_start_len_ptr + mid)
            mid_val = val // BLOCK_Q + mid if use_q_block_mode else val
            if mid_val <= target_idx:
                left = mid + 1
            else:
                right = mid
        return left - 1

    @triton.jit
    def kernel_unified_attention_2d(
        output_ptr,
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        sink_ptr,
        block_tables_ptr,
        seq_lens_ptr,
        alibi_slopes_ptr,
        qq_bias_ptr,
        scale,
        k_scale,
        v_scale,
        out_scale,
        softcap,
        num_query_heads: tl.constexpr,
        num_queries_per_kv: tl.constexpr,
        block_table_stride: tl.int64,
        query_stride_0: tl.int64,
        query_stride_1: tl.int64,
        output_stride_0: tl.int64,
        output_stride_1: tl.int64,
        qq_bias_stride_0: tl.int64,
        BLOCK_SIZE: tl.constexpr,
        TILE_SIZE: tl.constexpr,
        HEAD_SIZE: tl.constexpr,
        HEAD_SIZE_PADDED: tl.constexpr,
        USE_ALIBI_SLOPES: tl.constexpr,
        USE_QQ_BIAS: tl.constexpr,
        USE_SOFTCAP: tl.constexpr,
        USE_SINKS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        USE_MM_PREFIX: tl.constexpr,
        MAX_MM_RANGES: tl.constexpr,
        mm_prefix_range_ptr,
        stride_k_cache_0: tl.int64,
        stride_k_cache_1: tl.int64,
        stride_k_cache_2: tl.int64,
        stride_k_cache_3: tl.constexpr,
        stride_v_cache_0: tl.int64,
        stride_v_cache_1: tl.int64,
        stride_v_cache_2: tl.int64,
        stride_v_cache_3: tl.constexpr,
        query_start_len_ptr,
        BLOCK_Q: tl.constexpr,
        num_seqs: tl.int32,
        BLOCK_M: tl.constexpr,
        USE_NVFP4_TC: tl.constexpr,
        USE_FP8: tl.constexpr,
        USE_NVFP4: tl.constexpr,
        NUM_SCALES: tl.constexpr,
        DATA_BYTES: tl.constexpr,
        FP8_MIN: tl.constexpr,
        FP8_MAX: tl.constexpr,
    ):
        q_block_global_idx = tl.program_id(0)
        kv_head_idx = tl.program_id(1)
        hg_idx = tl.program_id(2)
        seq_idx = find_seq_idx(
            query_start_len_ptr, q_block_global_idx, num_seqs, BLOCK_Q, True
        )
        q_block_start_idx = tl.load(query_start_len_ptr + seq_idx) // BLOCK_Q + seq_idx
        q_block_local_idx = q_block_global_idx - q_block_start_idx
        cur_batch_in_all_start_index = tl.load(query_start_len_ptr + seq_idx)
        cur_batch_in_all_stop_index = tl.load(query_start_len_ptr + seq_idx + 1)
        cur_batch_query_len = cur_batch_in_all_stop_index - cur_batch_in_all_start_index
        if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
            return
        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_SIZE_PADDED)
        offs_t = tl.arange(0, TILE_SIZE)
        q_head = kv_head_idx * num_queries_per_kv + hg_idx * BLOCK_M + offs_m
        head_mask = q_head < (kv_head_idx * num_queries_per_kv + num_queries_per_kv)
        query_pos = q_block_local_idx * BLOCK_Q
        query_offset_full = (
            (cur_batch_in_all_start_index + query_pos) * query_stride_0
            + q_head[:, None] * query_stride_1
            + offs_d[None, :]
        )
        dim_mask = tl.where(offs_d < HEAD_SIZE, 1, 0).to(tl.int1)
        query_mask_0 = tl.where(query_pos < cur_batch_query_len, 1, 0).to(tl.int1)
        Q = tl.load(
            query_ptr + query_offset_full,
            mask=dim_mask[None, :] & query_mask_0 & head_mask[:, None],
            other=0.0,
        )
        L = tl.zeros([BLOCK_M], dtype=tl.float32)
        M = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_SIZE_PADDED], dtype=tl.float32)
        if USE_NVFP4_TC:
            Q_fp8 = Q.to(tl.float8e4nv)
            # Triton 3.6.0 requires lhs_scale shape [M, K//32] for dot_scaled
            Q_scale = tl.full((BLOCK_M, HEAD_SIZE_PADDED // 32), 127, dtype=tl.uint8)
        seq_len = tl.load(seq_lens_ptr + seq_idx)
        context_len = seq_len - cur_batch_query_len
        max_seq_prefix_len = tl.minimum(context_len + query_pos + 1, seq_len)
        num_tiles = cdiv_fn(max_seq_prefix_len, TILE_SIZE)
        block_table_offset = seq_idx * block_table_stride
        for j in range(0, num_tiles):
            seq_offset = j * TILE_SIZE + offs_t
            tile_mask = seq_offset < max_seq_prefix_len
            physical_block_idx = tl.load(
                block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE
            ).to(tl.int64)
            k_packed_data_offset = (
                physical_block_idx[None, :] * stride_k_cache_0
                + kv_head_idx * stride_k_cache_2
                + (offs_d[:, None] // 2) * stride_k_cache_3
                + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
            )
            K_u8 = tl.load(
                key_cache_ptr + k_packed_data_offset,
                mask=dim_mask[:, None] & tile_mask[None, :],
                other=0,
            ).to(tl.uint8)
            K = nvfp4_to_fp8_e4m3(
                tl.where((offs_d[:, None] & 1) == 0, K_u8 & 0xF, K_u8 >> 4)
            )
            v_packed_data_offset = (
                physical_block_idx[:, None] * stride_v_cache_0
                + kv_head_idx * stride_v_cache_2
                + (offs_d[None, :] // 2) * stride_v_cache_3
                + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
            )
            V_u8 = tl.load(
                value_cache_ptr + v_packed_data_offset,
                mask=dim_mask[None, :] & tile_mask[:, None],
                other=0,
            ).to(tl.uint8)
            V = nvfp4_to_fp8_e4m3(
                tl.where((offs_d[None, :] & 1) == 0, V_u8 & 0xF, V_u8 >> 4)
            )
            # High-precision reduction: max(s0, s1) per 32 elements.
            K_NUM_SCALES: tl.constexpr = NUM_SCALES // 2
            offs_ks0 = tl.arange(0, K_NUM_SCALES) * 2
            offs_ks1 = offs_ks0 + 1

            K_scale_ptr = key_cache_ptr + (
                physical_block_idx[:, None] * stride_k_cache_0
                + kv_head_idx * stride_k_cache_2
                + (seq_offset % BLOCK_SIZE)[:, None] * stride_k_cache_1
                + DATA_BYTES * stride_k_cache_3
            )

            s0 = tl.load(
                K_scale_ptr + offs_ks0[None, :] * stride_k_cache_3,
                mask=tl.broadcast_to(tile_mask[:, None], (TILE_SIZE, K_NUM_SCALES)),
                other=127,
            ).to(tl.uint8)
            s1 = tl.load(
                K_scale_ptr + offs_ks1[None, :] * stride_k_cache_3,
                mask=tl.broadcast_to(tile_mask[:, None], (TILE_SIZE, K_NUM_SCALES)),
                other=127,
            ).to(tl.uint8)
            K_scale_u8 = tl.maximum(s0, s1)
            V_scale_u8 = tl.load(
                value_cache_ptr
                + (
                    physical_block_idx[:, None] * stride_v_cache_0
                    + kv_head_idx * stride_v_cache_2
                    + (DATA_BYTES + tl.arange(0, NUM_SCALES))[None, :]
                    * stride_v_cache_3
                    + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
                ),
                mask=tl.broadcast_to(tile_mask[:, None], (TILE_SIZE, NUM_SCALES)),
                other=127,
            ).to(tl.uint8)
            S = tl.zeros(shape=(BLOCK_M, TILE_SIZE), dtype=tl.float32)
            if USE_NVFP4_TC:
                S += scale * tl.dot_scaled(
                    Q_fp8, Q_scale, "e4m3", K, K_scale_u8, "e4m3"
                )
            else:
                K_scale_v = tl.math.exp2(K_scale_u8.to(tl.float32) - 127.0).to(
                    tl.bfloat16
                )
                K_scale_full = tl.reshape(
                    tl.broadcast_to(K_scale_v[:, :, None], (TILE_SIZE, NUM_SCALES, 16)),
                    (TILE_SIZE, HEAD_SIZE_PADDED),
                )
                K_deq = K.to(tl.bfloat16) * tl.trans(K_scale_full)
                S += scale * tl.dot(Q.to(tl.bfloat16), K_deq).to(tl.float32)
            S = tl.where(
                query_mask_0
                & head_mask[:, None]
                & (seq_offset[None, :] <= (context_len + query_pos)),
                S,
                float("-inf"),
            )
            m_j = tl.maximum(M, tl.max(S, axis=1))
            m_j = tl.where(m_j > float("-inf"), m_j, 0.0)
            P = tl.exp(S - m_j[:, None])
            l_j = tl.sum(P, axis=1)
            alpha = tl.exp(M - m_j)
            acc = acc * alpha[:, None]
            L = L * alpha + l_j
            M = m_j
            V_scale_v = tl.math.exp2(V_scale_u8.to(tl.float32) - 127.0).to(tl.bfloat16)
            V_scale_full = tl.reshape(
                tl.broadcast_to(V_scale_v[:, :, None], (TILE_SIZE, NUM_SCALES, 16)),
                (TILE_SIZE, HEAD_SIZE_PADDED),
            )
            V_deq = V.to(tl.bfloat16) * V_scale_full
            acc += tl.dot(P.to(tl.bfloat16), V_deq).to(tl.float32)
        acc = acc / L[:, None]
        tl.store(
            output_ptr
            + (
                query_pos * output_stride_0
                + q_head[:, None] * output_stride_1
                + offs_d[None, :]
            ),
            acc,
            mask=dim_mask[None, :] & query_mask_0 & head_mask[:, None],
        )

    def dequantize_nvfp4_simple(packed_data, scales):
        N, packed_D = packed_data.shape
        D = packed_D * 2
        nibble0 = packed_data.view(N, packed_D, 1) & 0xF
        nibble1 = (packed_data.view(N, packed_D, 1) >> 4) & 0xF
        nibbles = torch.cat([nibble0, nibble1], dim=2).reshape(N, D)
        mapping = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=packed_data.device
        )
        deq = mapping[(nibbles & 0x7).long()]
        deq[(nibbles & 0x8).bool()] *= -1.0
        return deq * torch.pow(2.0, scales.float() - 127.0).repeat_interleave(16, dim=1)

    # Test parameters
    HEAD_SIZE = 128
    BLOCK_SIZE = 16
    TILE_SIZE = 32
    BLOCK_M = 16
    NUM_QUERIES_PER_KV = 32
    NUM_KV_HEADS = 1
    NUM_HEADS = NUM_KV_HEADS * NUM_QUERIES_PER_KV
    SEQ_LEN = 128
    device = "cuda"
    TEST_TC = True  # ENABLED TO TEST FP8 TENSOR CORES WITH TRITON LATEST

    Q = torch.randn(
        (SEQ_LEN, NUM_HEADS, HEAD_SIZE), device=device, dtype=torch.bfloat16
    )
    K_cache = torch.zeros(
        ((SEQ_LEN + BLOCK_SIZE - 1) // BLOCK_SIZE, BLOCK_SIZE, NUM_KV_HEADS, 64 + 8),
        device=device,
        dtype=torch.uint8,
    )
    V_cache = torch.zeros(
        ((SEQ_LEN + BLOCK_SIZE - 1) // BLOCK_SIZE, BLOCK_SIZE, NUM_KV_HEADS, 64 + 8),
        device=device,
        dtype=torch.uint8,
    )
    K_cache[:, :, :, :64] = torch.randint(
        0,
        256,
        (K_cache.shape[0], BLOCK_SIZE, NUM_KV_HEADS, 64),
        device=device,
        dtype=torch.uint8,
    )
    V_cache[:, :, :, :64] = torch.randint(
        0,
        256,
        (V_cache.shape[0], BLOCK_SIZE, NUM_KV_HEADS, 64),
        device=device,
        dtype=torch.uint8,
    )
    K_cache[:, :, :, 64:] = 127
    V_cache[:, :, :, 64:] = 127

    # FIXED REFERENCE LOGIC
    K_full = dequantize_nvfp4_simple(
        K_cache[:, :, :, :64].reshape(-1, 64), K_cache[:, :, :, 64:].reshape(-1, 8)
    ).reshape(-1, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE)
    V_full = dequantize_nvfp4_simple(
        V_cache[:, :, :, :64].reshape(-1, 64), V_cache[:, :, :, 64:].reshape(-1, 8)
    ).reshape(-1, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE)
    K_ref = (
        K_full.permute(2, 0, 1, 3)
        .repeat_interleave(NUM_QUERIES_PER_KV, dim=0)
        .reshape(NUM_HEADS, -1, HEAD_SIZE)[:, :SEQ_LEN, :]
    )
    V_ref = (
        V_full.permute(2, 0, 1, 3)
        .repeat_interleave(NUM_QUERIES_PER_KV, dim=0)
        .reshape(NUM_HEADS, -1, HEAD_SIZE)[:, :SEQ_LEN, :]
    )
    Q_ref = Q.transpose(0, 1)
    scale_factor = 1.0 / (HEAD_SIZE**0.5)
    attn = torch.matmul(Q_ref.float(), K_ref.transpose(-2, -1).float()) * scale_factor
    attn.masked_fill_(
        torch.tril(torch.ones((SEQ_LEN, SEQ_LEN), device=device)) == 0, float("-inf")
    )
    ref_out = (
        torch.matmul(torch.softmax(attn, dim=-1), V_ref.float())
        .to(torch.bfloat16)
        .transpose(0, 1)
    )

    # Triton
    out = torch.zeros_like(Q)
    block_tables = torch.arange(V_cache.shape[0], device=device).reshape(1, -1).int()
    query_start_len = torch.tensor([0, SEQ_LEN], device=device, dtype=torch.int32)
    seq_lens = torch.tensor([SEQ_LEN], device=device, dtype=torch.int32)
    grid = (SEQ_LEN, NUM_KV_HEADS, (NUM_QUERIES_PER_KV + BLOCK_M - 1) // BLOCK_M)
    print(f"Testing Triton with BLOCK_M={BLOCK_M}, grid={grid}, TEST_TC={TEST_TC}")
    kernel_unified_attention_2d[grid](
        out,
        Q,
        K_cache,
        V_cache,
        None,
        block_tables,
        seq_lens,
        None,
        None,
        scale_factor,
        None,
        None,
        None,
        0.0,
        NUM_HEADS,
        NUM_QUERIES_PER_KV,
        block_tables.stride(0),
        Q.stride(0),
        Q.stride(1),
        out.stride(0),
        out.stride(1),
        0,
        BLOCK_SIZE,
        TILE_SIZE,
        HEAD_SIZE,
        HEAD_SIZE,
        False,
        False,
        False,
        False,
        0,
        False,
        0,
        None,
        K_cache.stride(0),
        K_cache.stride(1),
        K_cache.stride(2),
        K_cache.stride(3),
        V_cache.stride(0),
        V_cache.stride(1),
        V_cache.stride(2),
        V_cache.stride(3),
        query_start_len,
        1,
        1,
        BLOCK_M,
        TEST_TC,
        False,
        True,
        8,
        64,
        -448.0,
        448.0,
    )
    max_diff = (out.float() - ref_out.float()).abs().max().item()
    print(f"Max Diff: {max_diff}")
    if max_diff < 0.1:
        print("✅ Correctness Verified!")
    else:
        print("❌ Correctness Failed!")


@app.local_entrypoint()
def main():
    test_correctness.remote()

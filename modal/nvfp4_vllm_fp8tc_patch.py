# modal/nvfp4_vllm_fp8tc_patch.py
# Run:
#   python3 -m modal run modal/nvfp4_vllm_fp8tc_patch.py

import modal

app = modal.App("nvfp4-kernel-validator-fp8tc")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu24.04", add_python="3.11")
    .apt_install("git", "build-essential", "clang", "python3-dev")
    .run_commands("pip install --upgrade pip")
    .run_commands(
        "pip install torch==2.9.0 torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu128"
    )
    .run_commands(
        "pip install flashinfer-python==0.5.3 flashinfer-cubin==0.5.3 flashinfer-jit-cache==0.5.3 "
        "--extra-index-url https://flashinfer.ai/whl/cu128"
    )
    .run_commands(
        "pip install 'transformers>=4.57.1,!=4.57.2' sentence-transformers numpy==2.2.0 pandas polars "
        "datasets==3.2.0 scipy 'openai-harmony>=0.0.8' sentencepiece protobuf msgspec ninja"
    )
    .run_commands("pip install vllm==0.13.0")
    .run_commands("pip install pybind11 cmake ninja")
    .run_commands("pip install -v 'git+https://github.com/triton-lang/triton.git@main'")
)


@app.function(image=image, gpu="H100", timeout=60 * 30)
def test_correctness():
    import time
    import torch
    import triton
    import triton.language as tl

    # -------------------------
    # NVFP4 (E2M1) -> FP8 (E4M3FN) bridge
    # -------------------------
    @triton.jit
    def e2m1_to_fp8_e4m3(nibble):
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
                            tl.where(
                                mag == 5, 0x44, tl.where(mag == 6, 0x48, 0x4C)
                            ),
                        ),
                    ),
                ),
            ),
        )

        bits = tl.where(is_neg, bits | 0x80, bits)
        return bits.to(tl.int8).to(tl.float8e4nv, bitcast=True)

    # -------------------------
    # FP8-TC QK + FP8 PV kernel (paged KV, NVFP4 layout)
    #
    # Layout per token row:
    #   data_bytes = HEAD_SIZE // 2          (packed nibbles, 2 vals per byte)
    #   num_scales = HEAD_SIZE // 32         (1 exp2 scale byte per 32 dims)
    #   row_bytes  = data_bytes + num_scales + pad_bytes (pad to 4 bytes)
    # -------------------------
    @triton.jit
    def kernel_nvfp4_fp8tc_attention(
        output_ptr,
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        block_tables_ptr,
        seq_lens_ptr,
        scale,  # float32 softmax scale
        num_heads: tl.constexpr,
        num_kv_heads: tl.constexpr,
        num_queries_per_kv: tl.constexpr,
        HEAD_SIZE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        TILE_SIZE: tl.constexpr,
        BLOCK_H: tl.constexpr,  # heads per group
        P_SEGMENT: tl.constexpr,  # P quant segment length
        # strides
        stride_q_t: tl.int64,
        stride_q_h: tl.int64,
        stride_k0: tl.int64,
        stride_k1: tl.int64,
        stride_k2: tl.int64,
        stride_k3: tl.int64,
        stride_v0: tl.int64,
        stride_v1: tl.int64,
        stride_v2: tl.int64,
        stride_v3: tl.int64,
    ):
        q_id = tl.program_id(0)  # token index
        kvh = tl.program_id(1)  # kv head
        hg = tl.program_id(2)  # head group

        offs_h = tl.arange(0, BLOCK_H)
        q_head_base = kvh * num_queries_per_kv + hg * BLOCK_H
        q_head = q_head_base + offs_h
        head_mask = q_head < (kvh * num_queries_per_kv + num_queries_per_kv)

        NUM_SCALES: tl.constexpr = HEAD_SIZE // 32
        DATA_BYTES: tl.constexpr = HEAD_SIZE // 2

        offs_d32 = tl.arange(0, 32)
        offs_t = tl.arange(0, TILE_SIZE)

        M = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
        L = tl.zeros([BLOCK_H], dtype=tl.float32)

        acc0 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc1 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc2 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc3 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc4 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc5 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc6 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc7 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)

        seq_len = tl.load(seq_lens_ptr + 0).to(tl.int32)
        num_tiles = (seq_len + TILE_SIZE - 1) // TILE_SIZE

        for j in range(num_tiles):
            seq_offset = j * TILE_SIZE + offs_t
            tile_mask = seq_offset < seq_len
            causal_mask = tile_mask & (seq_offset <= q_id)

            phys_blk = tl.load(
                block_tables_ptr + (seq_offset // BLOCK_SIZE), mask=tile_mask, other=0
            ).to(tl.int64)
            tok_in_blk = (seq_offset % BLOCK_SIZE).to(tl.int64)

            S = tl.zeros((BLOCK_H, TILE_SIZE), dtype=tl.float32)

            for g in tl.static_range(8):
                active = g < NUM_SCALES
                d0 = g * 32

                # Q chunk (32 lanes)
                q_ptrs = (
                    query_ptr
                    + q_id * stride_q_t
                    + q_head[:, None] * stride_q_h
                    + (d0 + offs_d32)[None, :]
                )
                Qg = tl.load(
                    q_ptrs,
                    mask=head_mask[:, None]
                    & active
                    & ((d0 + offs_d32)[None, :] < HEAD_SIZE),
                    other=0.0,
                ).to(tl.float32)

                # Per-row power-of-two scaling (quality-first)
                q_absmax = tl.max(tl.abs(Qg), axis=1)
                q_absmax = tl.where(q_absmax > 0, q_absmax, 1.0)
                q_scale = q_absmax / 448.0
                Qg_fp8 = (Qg / q_scale[:, None]).to(tl.float8e4nv)

                # K chunk (32 lanes)
                k_byte = (d0 // 2) + (offs_d32 // 2)
                k_ptrs = (
                    key_cache_ptr
                    + phys_blk[None, :] * stride_k0
                    + kvh * stride_k2
                    + tok_in_blk[None, :] * stride_k1
                    + k_byte[:, None] * stride_k3
                )
                K_u8 = tl.load(
                    k_ptrs,
                    mask=active
                    & causal_mask[None, :]
                    & ((d0 + offs_d32)[:, None] < HEAD_SIZE),
                    other=0,
                ).to(tl.uint8)

                K_nib = tl.where((offs_d32[:, None] & 1) == 0, K_u8 & 0xF, K_u8 >> 4)
                Kg_fp8 = e2m1_to_fp8_e4m3(K_nib)  # (32, TILE)

                # K micro-scale (one byte per token)
                ks_ptrs = (
                    key_cache_ptr
                    + phys_blk * stride_k0
                    + kvh * stride_k2
                    + tok_in_blk * stride_k1
                    + (DATA_BYTES + g) * stride_k3
                )
                K_scale_bits = tl.load(ks_ptrs, mask=active & causal_mask, other=0).to(
                    tl.uint8
                )
                K_scale = tl.exp2(K_scale_bits.to(tl.float32) - 127.0)

                Sg = tl.dot(Qg_fp8, Kg_fp8).to(tl.float32)  # FP8 TC (K=32)
                S += tl.where(active, Sg * (q_scale[:, None] * K_scale[None, :]), 0.0)

            S *= scale
            S = tl.where(head_mask[:, None] & causal_mask[None, :], S, float("-inf"))

            m_new = tl.maximum(M, tl.max(S, axis=1))
            m_new = tl.where(m_new > float("-inf"), m_new, 0.0)

            P = tl.exp(S - m_new[:, None])
            l_new = tl.sum(P, axis=1)
            alpha = tl.exp(M - m_new)

            acc0 *= alpha[:, None]
            acc1 *= alpha[:, None]
            acc2 *= alpha[:, None]
            acc3 *= alpha[:, None]
            acc4 *= alpha[:, None]
            acc5 *= alpha[:, None]
            acc6 *= alpha[:, None]
            acc7 *= alpha[:, None]

            L = L * alpha + l_new
            M = m_new

            if USE_BF16_PV:
                P_bf16 = P.to(tl.bfloat16)
            if USE_FP8_P_TILE:
                P_max = tl.max(P, axis=1)
                P_max = tl.where(P_max > 0, P_max, 1.0)
                P_scale = P_max / 448.0
                P_fp8 = (P / P_scale[:, None]).to(tl.float8e4nv)

            for g in tl.static_range(8):
                active = g < NUM_SCALES
                d0 = g * 32

                v_byte = (d0 // 2) + (offs_d32 // 2)
                v_ptrs = (
                    value_cache_ptr
                    + phys_blk[:, None] * stride_v0
                    + kvh * stride_v2
                    + tok_in_blk[:, None] * stride_v1
                    + v_byte[None, :] * stride_v3
                )
                V_u8 = tl.load(
                    v_ptrs,
                    mask=active
                    & causal_mask[:, None]
                    & ((d0 + offs_d32)[None, :] < HEAD_SIZE),
                    other=0,
                ).to(tl.uint8)
                V_nib = tl.where((offs_d32[None, :] & 1) == 0, V_u8 & 0xF, V_u8 >> 4)
                V_units = e2m1_to_fp8_e4m3(V_nib)  # (TILE,32)

                vs_ptrs = (
                    value_cache_ptr
                    + phys_blk * stride_v0
                    + kvh * stride_v2
                    + tok_in_blk * stride_v1
                    + (DATA_BYTES + g) * stride_v3
                )
                V_scale_bits = tl.load(vs_ptrs, mask=active & causal_mask, other=0).to(
                    tl.uint8
                )
                V_scale = tl.exp2(V_scale_bits.to(tl.float32) - 127.0)

                if USE_BF16_PV:
                    V_bf16 = (V_units.to(tl.float16) * V_scale[:, None]).to(
                        tl.bfloat16
                    )
                    acc_chunk = tl.dot(P_bf16, V_bf16).to(tl.float32)
                else:
                    P_scaled = P * V_scale[None, :]
                    acc_chunk = tl.zeros((BLOCK_H, 32), dtype=tl.float32)
                    for t0 in tl.static_range(0, TILE_SIZE, P_SEGMENT):
                        seg_mask = (offs_t >= t0) & (offs_t < (t0 + P_SEGMENT))
                        P_seg = tl.where(seg_mask[None, :], P_scaled, 0.0)

                        P_max = tl.max(P_seg, axis=1)
                        P_max = tl.where(P_max > 0, P_max, 1.0)
                        P_scale = P_max / 448.0
                        P_fp8 = (P_seg / P_scale[:, None]).to(tl.float8e4nv)

                        acc_chunk += (
                            tl.dot(P_fp8, V_units).to(tl.float32) * P_scale[:, None]
                        )

                if g == 0:
                    acc0 += tl.where(active, acc_chunk, 0.0)
                if g == 1:
                    acc1 += tl.where(active, acc_chunk, 0.0)
                if g == 2:
                    acc2 += tl.where(active, acc_chunk, 0.0)
                if g == 3:
                    acc3 += tl.where(active, acc_chunk, 0.0)
                if g == 4:
                    acc4 += tl.where(active, acc_chunk, 0.0)
                if g == 5:
                    acc5 += tl.where(active, acc_chunk, 0.0)
                if g == 6:
                    acc6 += tl.where(active, acc_chunk, 0.0)
                if g == 7:
                    acc7 += tl.where(active, acc_chunk, 0.0)

        invL = 1.0 / tl.where(L > 0, L, 1.0)
        acc0 *= invL[:, None]
        acc1 *= invL[:, None]
        acc2 *= invL[:, None]
        acc3 *= invL[:, None]
        acc4 *= invL[:, None]
        acc5 *= invL[:, None]
        acc6 *= invL[:, None]
        acc7 *= invL[:, None]

        for g in tl.static_range(8):
            active = g < NUM_SCALES
            d0 = g * 32
            offs_d = d0 + offs_d32

            chunk = acc0
            if g == 1:
                chunk = acc1
            if g == 2:
                chunk = acc2
            if g == 3:
                chunk = acc3
            if g == 4:
                chunk = acc4
            if g == 5:
                chunk = acc5
            if g == 6:
                chunk = acc6
            if g == 7:
                chunk = acc7

            out_ptrs = (
                output_ptr
                + q_id * stride_q_t
                + q_head[:, None] * stride_q_h
                + offs_d[None, :]
            )
            tl.store(
                out_ptrs,
                chunk,
                mask=head_mask[:, None] & active & (offs_d[None, :] < HEAD_SIZE),
            )

    @triton.jit
    def kernel_nvfp4_fp8tc_attention_cache(
        output_ptr,
        query_fp8_ptr,
        query_scale_ptr,
        key_units_ptr,
        value_units_ptr,
        key_scale_ptr,
        value_scale_ptr,
        block_tables_ptr,
        seq_lens_ptr,
        scale,  # float32 softmax scale
        num_heads: tl.constexpr,
        num_kv_heads: tl.constexpr,
        num_queries_per_kv: tl.constexpr,
        HEAD_SIZE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        TILE_SIZE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        P_SEGMENT: tl.constexpr,
        USE_BF16_PV: tl.constexpr,
        USE_FP8_P_TILE: tl.constexpr,
        USE_V_SCALED_CACHE: tl.constexpr,
        USE_K_SCALED_CACHE: tl.constexpr,
        # strides
        stride_q_t: tl.int64,
        stride_q_h: tl.int64,
        stride_qs_t: tl.int64,
        stride_qs_h: tl.int64,
        stride_qs_s: tl.int64,
        stride_ku0: tl.int64,
        stride_ku1: tl.int64,
        stride_ku2: tl.int64,
        stride_ku3: tl.int64,
        stride_ks0: tl.int64,
        stride_ks1: tl.int64,
        stride_ks2: tl.int64,
        stride_ks3: tl.int64,
        stride_vu0: tl.int64,
        stride_vu1: tl.int64,
        stride_vu2: tl.int64,
        stride_vu3: tl.int64,
        stride_vs0: tl.int64,
        stride_vs1: tl.int64,
        stride_vs2: tl.int64,
        stride_vs3: tl.int64,
    ):
        q_id = tl.program_id(0)
        kvh = tl.program_id(1)
        hg = tl.program_id(2)

        offs_h = tl.arange(0, BLOCK_H)
        q_head_base = kvh * num_queries_per_kv + hg * BLOCK_H
        q_head = q_head_base + offs_h
        head_mask = q_head < (kvh * num_queries_per_kv + num_queries_per_kv)

        NUM_SCALES: tl.constexpr = HEAD_SIZE // 32

        offs_d32 = tl.arange(0, 32)
        offs_t = tl.arange(0, TILE_SIZE)

        M = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
        L = tl.zeros([BLOCK_H], dtype=tl.float32)

        acc0 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc1 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc2 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc3 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc4 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc5 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc6 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc7 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)

        seq_len = tl.load(seq_lens_ptr + 0).to(tl.int32)
        num_tiles = (seq_len + TILE_SIZE - 1) // TILE_SIZE

        for j in range(num_tiles):
            seq_offset = j * TILE_SIZE + offs_t
            tile_mask = seq_offset < seq_len
            causal_mask = tile_mask & (seq_offset <= q_id)

            phys_blk = tl.load(
                block_tables_ptr + (seq_offset // BLOCK_SIZE), mask=tile_mask, other=0
            ).to(tl.int64)
            tok_in_blk = (seq_offset % BLOCK_SIZE).to(tl.int64)

            S = tl.zeros((BLOCK_H, TILE_SIZE), dtype=tl.float32)

            for g in tl.static_range(8):
                active = g < NUM_SCALES
                d0 = g * 32

                q_ptrs = (
                    query_fp8_ptr
                    + q_id * stride_q_t
                    + q_head[:, None] * stride_q_h
                    + (d0 + offs_d32)[None, :]
                )
                Qg = tl.load(
                    q_ptrs,
                    mask=head_mask[:, None]
                    & active
                    & ((d0 + offs_d32)[None, :] < HEAD_SIZE),
                    other=0.0,
                ).to(tl.float8e4nv)

                qs_ptrs = (
                    query_scale_ptr
                    + q_id * stride_qs_t
                    + q_head * stride_qs_h
                    + g * stride_qs_s
                )
                Q_scale = tl.load(
                    qs_ptrs, mask=head_mask & active, other=1.0
                ).to(tl.float32)

                k_ptrs = (
                    key_units_ptr
                    + phys_blk[None, :] * stride_ku0
                    + kvh * stride_ku1
                    + (d0 + offs_d32)[:, None] * stride_ku2
                    + tok_in_blk[None, :] * stride_ku3
                )
                K_units = tl.load(
                    k_ptrs,
                    mask=active
                    & causal_mask[None, :]
                    & ((d0 + offs_d32)[:, None] < HEAD_SIZE),
                    other=0.0,
                ).to(tl.float8e4nv)

                Sg = tl.dot(Qg, K_units).to(tl.float32)
                if USE_K_SCALED_CACHE:
                    S += tl.where(active, Sg * Q_scale[:, None], 0.0)
                else:
                    ks_ptrs = (
                        key_scale_ptr
                        + phys_blk * stride_ks0
                        + tok_in_blk * stride_ks1
                        + kvh * stride_ks2
                        + g * stride_ks3
                    )
                    K_scale_bits = tl.load(
                        ks_ptrs, mask=active & causal_mask, other=127
                    ).to(tl.float32)
                    K_scale = tl.math.exp2(K_scale_bits - 127.0)
                    S += tl.where(
                        active, Sg * (Q_scale[:, None] * K_scale[None, :]), 0.0
                    )

            S *= scale
            S = tl.where(head_mask[:, None] & causal_mask[None, :], S, float("-inf"))

            m_new = tl.maximum(M, tl.max(S, axis=1))
            m_new = tl.where(m_new > float("-inf"), m_new, 0.0)

            P = tl.exp(S - m_new[:, None])
            l_new = tl.sum(P, axis=1)
            alpha = tl.exp(M - m_new)

            acc0 *= alpha[:, None]
            acc1 *= alpha[:, None]
            acc2 *= alpha[:, None]
            acc3 *= alpha[:, None]
            acc4 *= alpha[:, None]
            acc5 *= alpha[:, None]
            acc6 *= alpha[:, None]
            acc7 *= alpha[:, None]

            L = L * alpha + l_new
            M = m_new

            if USE_BF16_PV:
                P_bf16 = P.to(tl.bfloat16)
            if USE_FP8_P_TILE:
                P_max = tl.max(P, axis=1)
                P_max = tl.where(P_max > 0, P_max, 1.0)
                P_scale = P_max / 448.0
                P_fp8 = (P / P_scale[:, None]).to(tl.float8e4nv)

            for g in tl.static_range(8):
                active = g < NUM_SCALES
                d0 = g * 32

                v_ptrs = (
                    value_units_ptr
                    + phys_blk[:, None] * stride_vu0
                    + tok_in_blk[:, None] * stride_vu1
                    + kvh * stride_vu2
                    + (d0 + offs_d32)[None, :] * stride_vu3
                )
                V_units = tl.load(
                    v_ptrs,
                    mask=active
                    & causal_mask[:, None]
                    & ((d0 + offs_d32)[None, :] < HEAD_SIZE),
                    other=0.0,
                ).to(tl.float8e4nv)

                if USE_BF16_PV:
                    vs_ptrs = (
                        value_scale_ptr
                        + phys_blk * stride_vs0
                        + tok_in_blk * stride_vs1
                        + kvh * stride_vs2
                        + g * stride_vs3
                    )
                    V_scale_bits = tl.load(
                        vs_ptrs, mask=active & causal_mask, other=127
                    ).to(tl.float32)
                    V_scale = tl.math.exp2(V_scale_bits - 127.0)
                    V_bf16 = (V_units.to(tl.float16) * V_scale[:, None]).to(
                        tl.bfloat16
                    )
                    acc_chunk = tl.dot(P_bf16, V_bf16).to(tl.float32)
                elif USE_FP8_P_TILE and USE_V_SCALED_CACHE:
                    acc_chunk = (
                        tl.dot(P_fp8, V_units).to(tl.float32) * P_scale[:, None]
                    )
                else:
                    vs_ptrs = (
                        value_scale_ptr
                        + phys_blk * stride_vs0
                        + tok_in_blk * stride_vs1
                        + kvh * stride_vs2
                        + g * stride_vs3
                    )
                    V_scale_bits = tl.load(
                        vs_ptrs, mask=active & causal_mask, other=127
                    ).to(tl.float32)
                    V_scale = tl.math.exp2(V_scale_bits - 127.0)

                    P_scaled = P * V_scale[None, :]
                    acc_chunk = tl.zeros((BLOCK_H, 32), dtype=tl.float32)
                    for t0 in tl.static_range(0, TILE_SIZE, P_SEGMENT):
                        seg_mask = (offs_t >= t0) & (offs_t < (t0 + P_SEGMENT))
                        P_seg = tl.where(seg_mask[None, :], P_scaled, 0.0)

                        P_max = tl.max(P_seg, axis=1)
                        P_max = tl.where(P_max > 0, P_max, 1.0)
                        P_scale = P_max / 448.0
                        P_fp8 = (P_seg / P_scale[:, None]).to(tl.float8e4nv)

                        acc_chunk += (
                            tl.dot(P_fp8, V_units).to(tl.float32) * P_scale[:, None]
                        )

                if g == 0:
                    acc0 += tl.where(active, acc_chunk, 0.0)
                if g == 1:
                    acc1 += tl.where(active, acc_chunk, 0.0)
                if g == 2:
                    acc2 += tl.where(active, acc_chunk, 0.0)
                if g == 3:
                    acc3 += tl.where(active, acc_chunk, 0.0)
                if g == 4:
                    acc4 += tl.where(active, acc_chunk, 0.0)
                if g == 5:
                    acc5 += tl.where(active, acc_chunk, 0.0)
                if g == 6:
                    acc6 += tl.where(active, acc_chunk, 0.0)
                if g == 7:
                    acc7 += tl.where(active, acc_chunk, 0.0)

        invL = 1.0 / tl.where(L > 0, L, 1.0)
        acc0 *= invL[:, None]
        acc1 *= invL[:, None]
        acc2 *= invL[:, None]
        acc3 *= invL[:, None]
        acc4 *= invL[:, None]
        acc5 *= invL[:, None]
        acc6 *= invL[:, None]
        acc7 *= invL[:, None]

        for g in tl.static_range(8):
            active = g < NUM_SCALES
            d0 = g * 32
            offs_d = d0 + offs_d32

            chunk = acc0
            if g == 1:
                chunk = acc1
            if g == 2:
                chunk = acc2
            if g == 3:
                chunk = acc3
            if g == 4:
                chunk = acc4
            if g == 5:
                chunk = acc5
            if g == 6:
                chunk = acc6
            if g == 7:
                chunk = acc7

            out_ptrs = (
                output_ptr
                + q_id * stride_q_t
                + q_head[:, None] * stride_q_h
                + offs_d[None, :]
            )
            tl.store(
                out_ptrs,
                chunk,
                mask=head_mask[:, None] & active & (offs_d[None, :] < HEAD_SIZE),
            )

    @triton.jit
    def kernel_nvfp4_fp8tc_attention_cache_persistent(
        output_ptr,
        query_fp8_ptr,
        query_scale_ptr,
        key_units_ptr,
        value_units_ptr,
        key_scale_ptr,
        value_scale_ptr,
        block_tables_ptr,
        seq_lens_ptr,
        scale,  # float32 softmax scale
        num_heads: tl.constexpr,
        num_kv_heads: tl.constexpr,
        num_queries_per_kv: tl.constexpr,
        HEAD_SIZE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        TILE_SIZE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        ROWS: tl.constexpr,
        P_SEGMENT: tl.constexpr,
        USE_BF16_PV: tl.constexpr,
        USE_FP8_P_TILE: tl.constexpr,
        USE_V_SCALED_CACHE: tl.constexpr,
        USE_K_SCALED_CACHE: tl.constexpr,
        # strides
        stride_q_t: tl.int64,
        stride_q_h: tl.int64,
        stride_qs_t: tl.int64,
        stride_qs_h: tl.int64,
        stride_qs_s: tl.int64,
        stride_ku0: tl.int64,
        stride_ku1: tl.int64,
        stride_ku2: tl.int64,
        stride_ku3: tl.int64,
        stride_ks0: tl.int64,
        stride_ks1: tl.int64,
        stride_ks2: tl.int64,
        stride_ks3: tl.int64,
        stride_vu0: tl.int64,
        stride_vu1: tl.int64,
        stride_vu2: tl.int64,
        stride_vu3: tl.int64,
        stride_vs0: tl.int64,
        stride_vs1: tl.int64,
        stride_vs2: tl.int64,
        stride_vs3: tl.int64,
    ):
        q_block = tl.program_id(0)
        kvh = tl.program_id(1)
        hg = tl.program_id(2)

        offs_q = tl.arange(0, BLOCK_Q)
        offs_h = tl.arange(0, BLOCK_H)
        q_id = q_block * BLOCK_Q + offs_q
        q_head_base = kvh * num_queries_per_kv + hg * BLOCK_H
        q_head = q_head_base + offs_h

        q_mask = q_id < tl.load(seq_lens_ptr + 0)
        head_mask = q_head < (kvh * num_queries_per_kv + num_queries_per_kv)
        row_mask = tl.reshape(
            tl.broadcast_to(q_mask[:, None], (BLOCK_Q, BLOCK_H))
            & tl.broadcast_to(head_mask[None, :], (BLOCK_Q, BLOCK_H)),
            (ROWS,),
        )

        NUM_SCALES: tl.constexpr = HEAD_SIZE // 32

        offs_d32 = tl.arange(0, 32)
        offs_t = tl.arange(0, TILE_SIZE)
        M = tl.full([ROWS], float("-inf"), dtype=tl.float32)
        L = tl.zeros([ROWS], dtype=tl.float32)

        acc0 = tl.zeros([ROWS, 32], dtype=tl.float32)
        acc1 = tl.zeros([ROWS, 32], dtype=tl.float32)
        acc2 = tl.zeros([ROWS, 32], dtype=tl.float32)
        acc3 = tl.zeros([ROWS, 32], dtype=tl.float32)

        seq_len = tl.load(seq_lens_ptr + 0).to(tl.int32)
        num_tiles = (seq_len + TILE_SIZE - 1) // TILE_SIZE

        Qg0 = tl.zeros((ROWS, 32), dtype=tl.float8e4nv)
        Qg1 = tl.zeros((ROWS, 32), dtype=tl.float8e4nv)
        Qg2 = tl.zeros((ROWS, 32), dtype=tl.float8e4nv)
        Qg3 = tl.zeros((ROWS, 32), dtype=tl.float8e4nv)

        Qs0 = tl.zeros((ROWS,), dtype=tl.float32)
        Qs1 = tl.zeros((ROWS,), dtype=tl.float32)
        Qs2 = tl.zeros((ROWS,), dtype=tl.float32)
        Qs3 = tl.zeros((ROWS,), dtype=tl.float32)

        for g in tl.static_range(NUM_SCALES):
            d0 = g * 32

            q_ptrs = (
                query_fp8_ptr
                + q_id[:, None, None] * stride_q_t
                + q_head[None, :, None] * stride_q_h
                + (d0 + offs_d32)[None, None, :]
            )
            Qg = tl.load(
                q_ptrs,
                mask=q_mask[:, None, None]
                & head_mask[None, :, None]
                & ((d0 + offs_d32)[None, None, :] < HEAD_SIZE),
                other=0.0,
            ).to(tl.float8e4nv)
            Qg = tl.reshape(Qg, (ROWS, 32))

            qs_ptrs = (
                query_scale_ptr
                + q_id[:, None, None] * stride_qs_t
                + q_head[None, :, None] * stride_qs_h
                + g * stride_qs_s
            )
            Q_scale = tl.load(
                qs_ptrs,
                mask=q_mask[:, None, None] & head_mask[None, :, None],
                other=1.0,
            ).to(tl.float32)
            Q_scale = tl.reshape(Q_scale, (ROWS,))

            if g == 0:
                Qg0 = Qg
                Qs0 = Q_scale
            if g == 1:
                Qg1 = Qg
                Qs1 = Q_scale
            if g == 2:
                Qg2 = Qg
                Qs2 = Q_scale
            if g == 3:
                Qg3 = Qg
                Qs3 = Q_scale

        for j in range(num_tiles):
            seq_offset = j * TILE_SIZE + offs_t
            tile_mask = seq_offset < seq_len
            causal_mask = seq_offset[None, :] <= q_id[:, None]
            causal_mask = tl.broadcast_to(
                causal_mask[:, None, :] & tile_mask[None, None, :],
                (BLOCK_Q, BLOCK_H, TILE_SIZE),
            )
            causal_mask = tl.reshape(causal_mask, (ROWS, TILE_SIZE))

            phys_blk = tl.load(
                block_tables_ptr + (seq_offset // BLOCK_SIZE), mask=tile_mask, other=0
            ).to(tl.int64)
            tok_in_blk = (seq_offset % BLOCK_SIZE).to(tl.int64)

            S = tl.zeros((ROWS, TILE_SIZE), dtype=tl.float32)

            for g in tl.static_range(NUM_SCALES):
                d0 = g * 32

                Qg = Qg0
                Q_scale = Qs0
                if g == 1:
                    Qg = Qg1
                    Q_scale = Qs1
                if g == 2:
                    Qg = Qg2
                    Q_scale = Qs2
                if g == 3:
                    Qg = Qg3
                    Q_scale = Qs3

                k_ptrs = (
                    key_units_ptr
                    + phys_blk[None, :] * stride_ku0
                    + kvh * stride_ku1
                    + (d0 + offs_d32)[:, None] * stride_ku2
                    + tok_in_blk[None, :] * stride_ku3
                )
                K_units = tl.load(
                    k_ptrs,
                    mask=tile_mask[None, :],
                    other=0.0,
                ).to(tl.float8e4nv)

                Sg = tl.dot(Qg, K_units).to(tl.float32)
                if USE_K_SCALED_CACHE:
                    S += Sg * Q_scale[:, None]
                else:
                    ks_ptrs = (
                        key_scale_ptr
                        + phys_blk * stride_ks0
                        + tok_in_blk * stride_ks1
                        + kvh * stride_ks2
                        + g * stride_ks3
                    )
                    K_scale_bits = tl.load(ks_ptrs, mask=tile_mask, other=127).to(
                        tl.float32
                    )
                    K_scale = tl.math.exp2(K_scale_bits - 127.0)
                    S += Sg * (Q_scale[:, None] * K_scale[None, :])

            S *= scale
            S = tl.where(row_mask[:, None] & causal_mask, S, float("-inf"))

            m_new = tl.maximum(M, tl.max(S, axis=1))
            m_new = tl.where(m_new > float("-inf"), m_new, 0.0)

            P = tl.exp(S - m_new[:, None])
            l_new = tl.sum(P, axis=1)
            alpha = tl.exp(M - m_new)

            acc0 *= alpha[:, None]
            acc1 *= alpha[:, None]
            acc2 *= alpha[:, None]
            acc3 *= alpha[:, None]

            L = L * alpha + l_new
            M = m_new

            if USE_BF16_PV:
                P_bf16 = P.to(tl.bfloat16)
            if USE_FP8_P_TILE:
                P_max = tl.max(P, axis=1)
                P_max = tl.where(P_max > 0, P_max, 1.0)
                P_scale = P_max / 448.0
                P_fp8 = (P / P_scale[:, None]).to(tl.float8e4nv)

            for g in tl.static_range(NUM_SCALES):
                d0 = g * 32

                v_ptrs = (
                    value_units_ptr
                    + phys_blk[:, None] * stride_vu0
                    + tok_in_blk[:, None] * stride_vu1
                    + kvh * stride_vu2
                    + (d0 + offs_d32)[None, :] * stride_vu3
                )
                V_units = tl.load(
                    v_ptrs,
                    mask=tile_mask[:, None],
                    other=0.0,
                ).to(tl.float8e4nv)

                if USE_BF16_PV:
                    vs_ptrs = (
                        value_scale_ptr
                        + phys_blk * stride_vs0
                        + tok_in_blk * stride_vs1
                        + kvh * stride_vs2
                        + g * stride_vs3
                    )
                    V_scale_bits = tl.load(vs_ptrs, mask=tile_mask, other=127).to(
                        tl.float32
                    )
                    V_scale = tl.math.exp2(V_scale_bits - 127.0)
                    V_bf16 = (V_units.to(tl.float16) * V_scale[:, None]).to(
                        tl.bfloat16
                    )
                    acc_chunk = tl.dot(P_bf16, V_bf16).to(tl.float32)
                elif USE_FP8_P_TILE and USE_V_SCALED_CACHE:
                    acc_chunk = (
                        tl.dot(P_fp8, V_units).to(tl.float32) * P_scale[:, None]
                    )
                else:
                    vs_ptrs = (
                        value_scale_ptr
                        + phys_blk * stride_vs0
                        + tok_in_blk * stride_vs1
                        + kvh * stride_vs2
                        + g * stride_vs3
                    )
                    V_scale_bits = tl.load(vs_ptrs, mask=tile_mask, other=127).to(
                        tl.float32
                    )
                    V_scale = tl.math.exp2(V_scale_bits - 127.0)
                    P_scaled = P * V_scale[None, :]
                    acc_chunk = tl.zeros((ROWS, 32), dtype=tl.float32)
                    for t0 in tl.static_range(0, TILE_SIZE, P_SEGMENT):
                        seg_mask = (offs_t >= t0) & (offs_t < (t0 + P_SEGMENT))
                        P_seg = tl.where(seg_mask[None, :], P_scaled, 0.0)

                        P_max = tl.max(P_seg, axis=1)
                        P_max = tl.where(P_max > 0, P_max, 1.0)
                        P_scale = P_max / 448.0
                        P_fp8 = (P_seg / P_scale[:, None]).to(tl.float8e4nv)

                        acc_chunk += (
                            tl.dot(P_fp8, V_units).to(tl.float32) * P_scale[:, None]
                        )

                if g == 0:
                    acc0 += acc_chunk
                if g == 1:
                    acc1 += acc_chunk
                if g == 2:
                    acc2 += acc_chunk
                if g == 3:
                    acc3 += acc_chunk

        invL = 1.0 / tl.where(L > 0, L, 1.0)
        acc0 *= invL[:, None]
        acc1 *= invL[:, None]
        acc2 *= invL[:, None]
        acc3 *= invL[:, None]

        for g in tl.static_range(NUM_SCALES):
            d0 = g * 32
            offs_d = d0 + offs_d32

            chunk = acc0
            if g == 1:
                chunk = acc1
            if g == 2:
                chunk = acc2
            if g == 3:
                chunk = acc3

            chunk = tl.reshape(chunk, (BLOCK_Q, BLOCK_H, 32))
            out_ptrs = (
                output_ptr
                + q_id[:, None, None] * stride_q_t
                + q_head[None, :, None] * stride_q_h
                + offs_d[None, None, :]
            )
            tl.store(
                out_ptrs,
                chunk,
                mask=q_mask[:, None, None]
                & head_mask[None, :, None]
                & (offs_d[None, None, :] < HEAD_SIZE),
            )

    @triton.jit
    def kernel_nvfp4_fp8tc_attention_cache_persistent_h64(
        output_ptr,
        query_fp8_ptr,
        query_scale_ptr,
        key_units_ptr,
        value_units_ptr,
        key_scale_ptr,
        value_scale_ptr,
        block_tables_ptr,
        seq_lens_ptr,
        scale,  # float32 softmax scale
        num_heads: tl.constexpr,
        num_kv_heads: tl.constexpr,
        num_queries_per_kv: tl.constexpr,
        HEAD_SIZE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        TILE_SIZE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        ROWS: tl.constexpr,
        P_SEGMENT: tl.constexpr,
        USE_BF16_PV: tl.constexpr,
        USE_FP8_P_TILE: tl.constexpr,
        USE_V_SCALED_CACHE: tl.constexpr,
        USE_K_SCALED_CACHE: tl.constexpr,
        # strides
        stride_q_t: tl.int64,
        stride_q_h: tl.int64,
        stride_qs_t: tl.int64,
        stride_qs_h: tl.int64,
        stride_qs_s: tl.int64,
        stride_ku0: tl.int64,
        stride_ku1: tl.int64,
        stride_ku2: tl.int64,
        stride_ku3: tl.int64,
        stride_ks0: tl.int64,
        stride_ks1: tl.int64,
        stride_ks2: tl.int64,
        stride_ks3: tl.int64,
        stride_vu0: tl.int64,
        stride_vu1: tl.int64,
        stride_vu2: tl.int64,
        stride_vu3: tl.int64,
        stride_vs0: tl.int64,
        stride_vs1: tl.int64,
        stride_vs2: tl.int64,
        stride_vs3: tl.int64,
    ):
        q_block = tl.program_id(0)
        kvh = tl.program_id(1)
        hg = tl.program_id(2)

        offs_q = tl.arange(0, BLOCK_Q)
        offs_h = tl.arange(0, BLOCK_H)
        q_id = q_block * BLOCK_Q + offs_q
        q_head_base = kvh * num_queries_per_kv + hg * BLOCK_H
        q_head = q_head_base + offs_h

        q_mask = q_id < tl.load(seq_lens_ptr + 0)
        head_mask = q_head < (kvh * num_queries_per_kv + num_queries_per_kv)
        row_mask = tl.reshape(
            tl.broadcast_to(q_mask[:, None], (BLOCK_Q, BLOCK_H))
            & tl.broadcast_to(head_mask[None, :], (BLOCK_Q, BLOCK_H)),
            (ROWS,),
        )

        offs_d32 = tl.arange(0, 32)
        offs_t = tl.arange(0, TILE_SIZE)

        M = tl.full([ROWS], float("-inf"), dtype=tl.float32)
        L = tl.zeros([ROWS], dtype=tl.float32)

        acc0 = tl.zeros([ROWS, 32], dtype=tl.float32)
        acc1 = tl.zeros([ROWS, 32], dtype=tl.float32)

        seq_len = tl.load(seq_lens_ptr + 0).to(tl.int32)
        num_tiles = (seq_len + TILE_SIZE - 1) // TILE_SIZE

        q_ptrs0 = (
            query_fp8_ptr
            + q_id[:, None, None] * stride_q_t
            + q_head[None, :, None] * stride_q_h
            + offs_d32[None, None, :]
        )
        Qg0 = tl.load(
            q_ptrs0,
            mask=q_mask[:, None, None] & head_mask[None, :, None],
            other=0.0,
        ).to(tl.float8e4nv)
        Qg0 = tl.reshape(Qg0, (ROWS, 32))

        qs_ptrs0 = (
            query_scale_ptr
            + q_id[:, None, None] * stride_qs_t
            + q_head[None, :, None] * stride_qs_h
            + 0 * stride_qs_s
        )
        Qs0 = tl.load(
            qs_ptrs0,
            mask=q_mask[:, None, None] & head_mask[None, :, None],
            other=1.0,
        ).to(tl.float32)
        Qs0 = tl.reshape(Qs0, (ROWS,))

        q_ptrs1 = (
            query_fp8_ptr
            + q_id[:, None, None] * stride_q_t
            + q_head[None, :, None] * stride_q_h
            + (32 + offs_d32)[None, None, :]
        )
        Qg1 = tl.load(
            q_ptrs1,
            mask=q_mask[:, None, None] & head_mask[None, :, None],
            other=0.0,
        ).to(tl.float8e4nv)
        Qg1 = tl.reshape(Qg1, (ROWS, 32))

        qs_ptrs1 = (
            query_scale_ptr
            + q_id[:, None, None] * stride_qs_t
            + q_head[None, :, None] * stride_qs_h
            + 1 * stride_qs_s
        )
        Qs1 = tl.load(
            qs_ptrs1,
            mask=q_mask[:, None, None] & head_mask[None, :, None],
            other=1.0,
        ).to(tl.float32)
        Qs1 = tl.reshape(Qs1, (ROWS,))

        for j in range(num_tiles):
            seq_offset = j * TILE_SIZE + offs_t
            tile_mask = seq_offset < seq_len
            causal_mask = seq_offset[None, :] <= q_id[:, None]
            causal_mask = tl.broadcast_to(
                causal_mask[:, None, :] & tile_mask[None, None, :],
                (BLOCK_Q, BLOCK_H, TILE_SIZE),
            )
            causal_mask = tl.reshape(causal_mask, (ROWS, TILE_SIZE))

            phys_blk = tl.load(
                block_tables_ptr + (seq_offset // BLOCK_SIZE), mask=tile_mask, other=0
            ).to(tl.int64)
            tok_in_blk = (seq_offset % BLOCK_SIZE).to(tl.int64)

            k_ptrs0 = (
                key_units_ptr
                + phys_blk[None, :] * stride_ku0
                + kvh * stride_ku1
                + offs_d32[:, None] * stride_ku2
                + tok_in_blk[None, :] * stride_ku3
            )
            K0 = tl.load(k_ptrs0, mask=tile_mask[None, :], other=0.0).to(
                tl.float8e4nv
            )

            k_ptrs1 = (
                key_units_ptr
                + phys_blk[None, :] * stride_ku0
                + kvh * stride_ku1
                + (32 + offs_d32)[:, None] * stride_ku2
                + tok_in_blk[None, :] * stride_ku3
            )
            K1 = tl.load(k_ptrs1, mask=tile_mask[None, :], other=0.0).to(
                tl.float8e4nv
            )

            S0 = tl.dot(Qg0, K0).to(tl.float32)
            S1 = tl.dot(Qg1, K1).to(tl.float32)
            if USE_K_SCALED_CACHE:
                S = S0 * Qs0[:, None] + S1 * Qs1[:, None]
            else:
                ks_ptrs0 = (
                    key_scale_ptr
                    + phys_blk * stride_ks0
                    + tok_in_blk * stride_ks1
                    + kvh * stride_ks2
                    + 0 * stride_ks3
                )
                K_scale0_bits = tl.load(ks_ptrs0, mask=tile_mask, other=127).to(
                    tl.float32
                )
                K_scale0 = tl.math.exp2(K_scale0_bits - 127.0)

                ks_ptrs1 = (
                    key_scale_ptr
                    + phys_blk * stride_ks0
                    + tok_in_blk * stride_ks1
                    + kvh * stride_ks2
                    + 1 * stride_ks3
                )
                K_scale1_bits = tl.load(ks_ptrs1, mask=tile_mask, other=127).to(
                    tl.float32
                )
                K_scale1 = tl.math.exp2(K_scale1_bits - 127.0)
                S = S0 * (Qs0[:, None] * K_scale0[None, :]) + S1 * (
                    Qs1[:, None] * K_scale1[None, :]
                )

            S *= scale
            S = tl.where(row_mask[:, None] & causal_mask, S, float("-inf"))

            m_new = tl.maximum(M, tl.max(S, axis=1))
            m_new = tl.where(m_new > float("-inf"), m_new, 0.0)

            P = tl.exp(S - m_new[:, None])
            l_new = tl.sum(P, axis=1)
            alpha = tl.exp(M - m_new)

            acc0 *= alpha[:, None]
            acc1 *= alpha[:, None]

            L = L * alpha + l_new
            M = m_new

            if USE_BF16_PV:
                P_bf16 = P.to(tl.bfloat16)
            if USE_FP8_P_TILE:
                P_max = tl.max(P, axis=1)
                P_max = tl.where(P_max > 0, P_max, 1.0)
                P_scale = P_max / 448.0
                P_fp8 = (P / P_scale[:, None]).to(tl.float8e4nv)

            v_ptrs0 = (
                value_units_ptr
                + phys_blk[:, None] * stride_vu0
                + tok_in_blk[:, None] * stride_vu1
                + kvh * stride_vu2
                + offs_d32[None, :] * stride_vu3
            )
            V0 = tl.load(v_ptrs0, mask=tile_mask[:, None], other=0.0).to(
                tl.float8e4nv
            )
            vs_ptrs0 = (
                value_scale_ptr
                + phys_blk * stride_vs0
                + tok_in_blk * stride_vs1
                + kvh * stride_vs2
                + 0 * stride_vs3
            )
            if USE_BF16_PV:
                V_scale0_bits = tl.load(vs_ptrs0, mask=tile_mask, other=127).to(
                    tl.float32
                )
                V_scale0 = tl.math.exp2(V_scale0_bits - 127.0)
                V0_bf16 = (V0.to(tl.float16) * V_scale0[:, None]).to(tl.bfloat16)
                acc0 += tl.dot(P_bf16, V0_bf16).to(tl.float32)
            elif USE_FP8_P_TILE and USE_V_SCALED_CACHE:
                acc0 += tl.dot(P_fp8, V0).to(tl.float32) * P_scale[:, None]
            else:
                V_scale0_bits = tl.load(vs_ptrs0, mask=tile_mask, other=127).to(
                    tl.float32
                )
                V_scale0 = tl.math.exp2(V_scale0_bits - 127.0)
                P_scaled0 = P * V_scale0[None, :]
                acc_chunk0 = tl.zeros((ROWS, 32), dtype=tl.float32)
                for t0 in tl.static_range(0, TILE_SIZE, P_SEGMENT):
                    seg_mask = (offs_t >= t0) & (offs_t < (t0 + P_SEGMENT))
                    P_seg = tl.where(seg_mask[None, :], P_scaled0, 0.0)

                    P_max = tl.max(P_seg, axis=1)
                    P_max = tl.where(P_max > 0, P_max, 1.0)
                    P_scale = P_max / 448.0
                    P_fp8 = (P_seg / P_scale[:, None]).to(tl.float8e4nv)

                    acc_chunk0 += (
                        tl.dot(P_fp8, V0).to(tl.float32) * P_scale[:, None]
                    )

                acc0 += acc_chunk0

            v_ptrs1 = (
                value_units_ptr
                + phys_blk[:, None] * stride_vu0
                + tok_in_blk[:, None] * stride_vu1
                + kvh * stride_vu2
                + (32 + offs_d32)[None, :] * stride_vu3
            )
            V1 = tl.load(v_ptrs1, mask=tile_mask[:, None], other=0.0).to(
                tl.float8e4nv
            )
            vs_ptrs1 = (
                value_scale_ptr
                + phys_blk * stride_vs0
                + tok_in_blk * stride_vs1
                + kvh * stride_vs2
                + 1 * stride_vs3
            )
            if USE_BF16_PV:
                V_scale1_bits = tl.load(vs_ptrs1, mask=tile_mask, other=127).to(
                    tl.float32
                )
                V_scale1 = tl.math.exp2(V_scale1_bits - 127.0)
                V1_bf16 = (V1.to(tl.float16) * V_scale1[:, None]).to(tl.bfloat16)
                acc1 += tl.dot(P_bf16, V1_bf16).to(tl.float32)
            elif USE_FP8_P_TILE and USE_V_SCALED_CACHE:
                acc1 += tl.dot(P_fp8, V1).to(tl.float32) * P_scale[:, None]
            else:
                V_scale1_bits = tl.load(vs_ptrs1, mask=tile_mask, other=127).to(
                    tl.float32
                )
                V_scale1 = tl.math.exp2(V_scale1_bits - 127.0)
                P_scaled1 = P * V_scale1[None, :]
                acc_chunk1 = tl.zeros((ROWS, 32), dtype=tl.float32)
                for t0 in tl.static_range(0, TILE_SIZE, P_SEGMENT):
                    seg_mask = (offs_t >= t0) & (offs_t < (t0 + P_SEGMENT))
                    P_seg = tl.where(seg_mask[None, :], P_scaled1, 0.0)

                    P_max = tl.max(P_seg, axis=1)
                    P_max = tl.where(P_max > 0, P_max, 1.0)
                    P_scale = P_max / 448.0
                    P_fp8 = (P_seg / P_scale[:, None]).to(tl.float8e4nv)

                    acc_chunk1 += (
                        tl.dot(P_fp8, V1).to(tl.float32) * P_scale[:, None]
                    )

                acc1 += acc_chunk1

        invL = 1.0 / tl.where(L > 0, L, 1.0)
        acc0 *= invL[:, None]
        acc1 *= invL[:, None]

        chunk0 = tl.reshape(acc0, (BLOCK_Q, BLOCK_H, 32))
        out_ptrs0 = (
            output_ptr
            + q_id[:, None, None] * stride_q_t
            + q_head[None, :, None] * stride_q_h
            + offs_d32[None, None, :]
        )
        tl.store(
            out_ptrs0,
            chunk0,
            mask=q_mask[:, None, None] & head_mask[None, :, None],
        )

        chunk1 = tl.reshape(acc1, (BLOCK_Q, BLOCK_H, 32))
        out_ptrs1 = (
            output_ptr
            + q_id[:, None, None] * stride_q_t
            + q_head[None, :, None] * stride_q_h
            + (32 + offs_d32)[None, None, :]
        )
        tl.store(
            out_ptrs1,
            chunk1,
            mask=q_mask[:, None, None] & head_mask[None, :, None],
        )

    @triton.jit
    def kernel_nvfp4_build_compute_cache(
        cache_ptr,
        units_ptr,
        scales_ptr,
        # strides
        stride_c0: tl.int64,
        stride_c1: tl.int64,
        stride_c2: tl.int64,
        stride_c3: tl.int64,
        stride_u0: tl.int64,
        stride_u1: tl.int64,
        stride_u2: tl.int64,
        stride_u3: tl.int64,
        stride_s0: tl.int64,
        stride_s1: tl.int64,
        stride_s2: tl.int64,
        stride_s3: tl.int64,
        BLOCK_SIZE: tl.constexpr,
        HEAD_SIZE: tl.constexpr,
        TRANSPOSE: tl.constexpr,
        FOLD_SCALES: tl.constexpr,
    ):
        blk = tl.program_id(0)
        kvh = tl.program_id(1)

        DATA_BYTES: tl.constexpr = HEAD_SIZE // 2
        NUM_SCALES: tl.constexpr = HEAD_SIZE // 32

        offs_t = tl.arange(0, BLOCK_SIZE)
        offs_d = tl.arange(0, HEAD_SIZE)
        offs_g = tl.arange(0, NUM_SCALES)

        byte_idx = offs_d // 2
        is_high = (offs_d % 2) == 1

        packed_ptrs = (
            cache_ptr
            + blk * stride_c0
            + offs_t[:, None] * stride_c1
            + kvh * stride_c2
            + byte_idx[None, :] * stride_c3
        )
        packed = tl.load(packed_ptrs)
        low = packed & 0xF
        high = packed >> 4
        nib = tl.where(is_high[None, :], high, low)
        units = e2m1_to_fp8_e4m3(nib)

        if FOLD_SCALES:
            g_idx = offs_d // 32
            scale_ptrs_fold = (
                cache_ptr
                + blk * stride_c0
                + offs_t[:, None] * stride_c1
                + kvh * stride_c2
                + (DATA_BYTES + g_idx[None, :]) * stride_c3
            )
            scale_bits = tl.load(scale_ptrs_fold)
            scale_vals = tl.math.exp2(scale_bits.to(tl.float32) - 127.0)
            units = (units.to(tl.float16) * scale_vals).to(tl.float8e4nv)

        if TRANSPOSE:
            out_ptrs = (
                units_ptr
                + blk * stride_u0
                + kvh * stride_u1
                + offs_d[None, :] * stride_u2
                + offs_t[:, None] * stride_u3
            )
        else:
            out_ptrs = (
                units_ptr
                + blk * stride_u0
                + offs_t[:, None] * stride_u1
                + kvh * stride_u2
                + offs_d[None, :] * stride_u3
            )
        tl.store(out_ptrs, units)

        scale_ptrs = (
            cache_ptr
            + blk * stride_c0
            + offs_t[:, None] * stride_c1
            + kvh * stride_c2
            + (DATA_BYTES + offs_g[None, :]) * stride_c3
        )
        scales_u8 = tl.load(scale_ptrs)
        scale_out_ptrs = (
            scales_ptr
            + blk * stride_s0
            + offs_t[:, None] * stride_s1
            + kvh * stride_s2
            + offs_g[None, :] * stride_s3
        )
        tl.store(scale_out_ptrs, scales_u8)

    @triton.jit
    def kernel_nvfp4_fp8tc_attention_hybrid(
        output_ptr,
        query_fp8_ptr,
        query_scale_ptr,
        key_cache_ptr,
        value_cache_ptr,
        key_units_ptr,
        value_units_ptr,
        key_scale_ptr,
        value_scale_ptr,
        block_tables_ptr,
        seq_lens_ptr,
        hot_block_start,
        scale,
        num_heads: tl.constexpr,
        num_kv_heads: tl.constexpr,
        num_queries_per_kv: tl.constexpr,
        HEAD_SIZE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        TILE_SIZE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        P_SEGMENT: tl.constexpr,
        USE_BF16_PV: tl.constexpr,
        # strides
        stride_q_t: tl.int64,
        stride_q_h: tl.int64,
        stride_qs_t: tl.int64,
        stride_qs_h: tl.int64,
        stride_qs_s: tl.int64,
        stride_kc0: tl.int64,
        stride_kc1: tl.int64,
        stride_kc2: tl.int64,
        stride_kc3: tl.int64,
        stride_vc0: tl.int64,
        stride_vc1: tl.int64,
        stride_vc2: tl.int64,
        stride_vc3: tl.int64,
        stride_ku0: tl.int64,
        stride_ku1: tl.int64,
        stride_ku2: tl.int64,
        stride_ku3: tl.int64,
        stride_ks0: tl.int64,
        stride_ks1: tl.int64,
        stride_ks2: tl.int64,
        stride_ks3: tl.int64,
        stride_vu0: tl.int64,
        stride_vu1: tl.int64,
        stride_vu2: tl.int64,
        stride_vu3: tl.int64,
        stride_vs0: tl.int64,
        stride_vs1: tl.int64,
        stride_vs2: tl.int64,
        stride_vs3: tl.int64,
    ):
        q_id = tl.program_id(0)
        kvh = tl.program_id(1)
        hg = tl.program_id(2)

        offs_h = tl.arange(0, BLOCK_H)
        q_head_base = kvh * num_queries_per_kv + hg * BLOCK_H
        q_head = q_head_base + offs_h
        head_mask = q_head < (kvh * num_queries_per_kv + num_queries_per_kv)

        NUM_SCALES: tl.constexpr = HEAD_SIZE // 32
        DATA_BYTES: tl.constexpr = HEAD_SIZE // 2

        offs_d32 = tl.arange(0, 32)
        offs_t = tl.arange(0, TILE_SIZE)

        M = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
        L = tl.zeros([BLOCK_H], dtype=tl.float32)

        acc0 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc1 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc2 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc3 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc4 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc5 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc6 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)
        acc7 = tl.zeros([BLOCK_H, 32], dtype=tl.float32)

        seq_len = tl.load(seq_lens_ptr + 0).to(tl.int32)
        num_tiles = (seq_len + TILE_SIZE - 1) // TILE_SIZE

        for j in range(num_tiles):
            seq_offset = j * TILE_SIZE + offs_t
            tile_mask = seq_offset < seq_len
            causal_mask = tile_mask & (seq_offset <= q_id)

            phys_blk = tl.load(
                block_tables_ptr + (seq_offset // BLOCK_SIZE), mask=tile_mask, other=0
            ).to(tl.int64)
            tok_in_blk = (seq_offset % BLOCK_SIZE).to(tl.int64)

            cache_mask = phys_blk >= hot_block_start
            cache_blk = tl.where(cache_mask, phys_blk - hot_block_start, 0)
            cache_mask = cache_mask & causal_mask
            nv_mask = causal_mask & (~cache_mask)

            S = tl.zeros((BLOCK_H, TILE_SIZE), dtype=tl.float32)

            for g in tl.static_range(8):
                active = g < NUM_SCALES
                d0 = g * 32

                q_ptrs = (
                    query_fp8_ptr
                    + q_id * stride_q_t
                    + q_head[:, None] * stride_q_h
                    + (d0 + offs_d32)[None, :]
                )
                Qg = tl.load(
                    q_ptrs,
                    mask=head_mask[:, None]
                    & active
                    & ((d0 + offs_d32)[None, :] < HEAD_SIZE),
                    other=0.0,
                ).to(tl.float8e4nv)

                qs_ptrs = (
                    query_scale_ptr
                    + q_id * stride_qs_t
                    + q_head * stride_qs_h
                    + g * stride_qs_s
                )
                Q_scale = tl.load(
                    qs_ptrs, mask=head_mask & active, other=1.0
                ).to(tl.float32)

                k_ptrs_cache = (
                    key_units_ptr
                    + cache_blk[None, :] * stride_ku0
                    + kvh * stride_ku1
                    + (d0 + offs_d32)[:, None] * stride_ku2
                    + tok_in_blk[None, :] * stride_ku3
                )
                K_units_cache = tl.load(
                    k_ptrs_cache,
                    mask=active
                    & cache_mask[None, :]
                    & ((d0 + offs_d32)[:, None] < HEAD_SIZE),
                    other=0.0,
                ).to(tl.float8e4nv)

                k_ptrs_nv = (
                    key_cache_ptr
                    + phys_blk[None, :] * stride_kc0
                    + tok_in_blk[None, :] * stride_kc1
                    + kvh * stride_kc2
                    + ((d0 + offs_d32)[:, None] // 2) * stride_kc3
                )
                K_u8 = tl.load(
                    k_ptrs_nv,
                    mask=active
                    & nv_mask[None, :]
                    & ((d0 + offs_d32)[:, None] < HEAD_SIZE),
                    other=0,
                ).to(tl.uint8)
                K_nib = tl.where((offs_d32[:, None] & 1) == 0, K_u8 & 0xF, K_u8 >> 4)
                K_units_nv = e2m1_to_fp8_e4m3(K_nib).to(tl.float8e4nv)

                K_units = (
                    (K_units_cache.to(tl.float16) + K_units_nv.to(tl.float16))
                    .to(tl.float8e4nv)
                )

                ks_ptrs_cache = (
                    key_scale_ptr
                    + cache_blk * stride_ks0
                    + tok_in_blk * stride_ks1
                    + kvh * stride_ks2
                    + g * stride_ks3
                )
                K_scale_cache_bits = tl.load(
                    ks_ptrs_cache, mask=active & cache_mask, other=0
                ).to(tl.float32)
                K_scale_cache = tl.math.exp2(K_scale_cache_bits - 127.0)
                K_scale_cache = tl.where(cache_mask, K_scale_cache, 0.0)

                ks_ptrs_nv = (
                    key_cache_ptr
                    + phys_blk * stride_kc0
                    + tok_in_blk * stride_kc1
                    + kvh * stride_kc2
                    + (DATA_BYTES + g) * stride_kc3
                )
                K_scale_bits = tl.load(
                    ks_ptrs_nv, mask=active & nv_mask, other=0
                ).to(tl.uint8)
                K_scale_nv = tl.math.exp2(K_scale_bits.to(tl.float32) - 127.0)

                K_scale = K_scale_cache + K_scale_nv

                Sg = tl.dot(Qg, K_units).to(tl.float32)
                S += tl.where(active, Sg * (Q_scale[:, None] * K_scale[None, :]), 0.0)

            S *= scale
            S = tl.where(head_mask[:, None] & causal_mask[None, :], S, float("-inf"))

            m_new = tl.maximum(M, tl.max(S, axis=1))
            m_new = tl.where(m_new > float("-inf"), m_new, 0.0)

            P = tl.exp(S - m_new[:, None])
            l_new = tl.sum(P, axis=1)
            alpha = tl.exp(M - m_new)

            acc0 *= alpha[:, None]
            acc1 *= alpha[:, None]
            acc2 *= alpha[:, None]
            acc3 *= alpha[:, None]
            acc4 *= alpha[:, None]
            acc5 *= alpha[:, None]
            acc6 *= alpha[:, None]
            acc7 *= alpha[:, None]

            L = L * alpha + l_new
            M = m_new

            for g in tl.static_range(8):
                active = g < NUM_SCALES
                d0 = g * 32

                v_ptrs_cache = (
                    value_units_ptr
                    + cache_blk[:, None] * stride_vu0
                    + tok_in_blk[:, None] * stride_vu1
                    + kvh * stride_vu2
                    + (d0 + offs_d32)[None, :] * stride_vu3
                )
                V_units_cache = tl.load(
                    v_ptrs_cache,
                    mask=active
                    & cache_mask[:, None]
                    & ((d0 + offs_d32)[None, :] < HEAD_SIZE),
                    other=0.0,
                ).to(tl.float8e4nv)

                v_ptrs_nv = (
                    value_cache_ptr
                    + phys_blk[:, None] * stride_vc0
                    + tok_in_blk[:, None] * stride_vc1
                    + kvh * stride_vc2
                    + ((d0 + offs_d32)[None, :] // 2) * stride_vc3
                )
                V_u8 = tl.load(
                    v_ptrs_nv,
                    mask=active
                    & nv_mask[:, None]
                    & ((d0 + offs_d32)[None, :] < HEAD_SIZE),
                    other=0,
                ).to(tl.uint8)
                V_nib = tl.where((offs_d32[None, :] & 1) == 0, V_u8 & 0xF, V_u8 >> 4)
                V_units_nv = e2m1_to_fp8_e4m3(V_nib).to(tl.float8e4nv)

                V_units = (
                    (V_units_cache.to(tl.float16) + V_units_nv.to(tl.float16))
                    .to(tl.float8e4nv)
                )

                vs_ptrs_cache = (
                    value_scale_ptr
                    + cache_blk * stride_vs0
                    + tok_in_blk * stride_vs1
                    + kvh * stride_vs2
                    + g * stride_vs3
                )
                V_scale_cache_bits = tl.load(
                    vs_ptrs_cache, mask=active & cache_mask, other=0
                ).to(tl.float32)
                V_scale_cache = tl.math.exp2(V_scale_cache_bits - 127.0)
                V_scale_cache = tl.where(cache_mask, V_scale_cache, 0.0)

                vs_ptrs_nv = (
                    value_cache_ptr
                    + phys_blk * stride_vc0
                    + tok_in_blk * stride_vc1
                    + kvh * stride_vc2
                    + (DATA_BYTES + g) * stride_vc3
                )
                V_scale_bits = tl.load(
                    vs_ptrs_nv, mask=active & nv_mask, other=0
                ).to(tl.uint8)
                V_scale_nv = tl.math.exp2(V_scale_bits.to(tl.float32) - 127.0)

                V_scale = V_scale_cache + V_scale_nv

                P_scaled = P * V_scale[None, :]
                acc_chunk = tl.zeros((BLOCK_H, 32), dtype=tl.float32)
                for t0 in tl.static_range(0, TILE_SIZE, P_SEGMENT):
                    seg_mask = (offs_t >= t0) & (offs_t < (t0 + P_SEGMENT))
                    P_seg = tl.where(seg_mask[None, :], P_scaled, 0.0)

                    P_max = tl.max(P_seg, axis=1)
                    P_max = tl.where(P_max > 0, P_max, 1.0)
                    P_scale = P_max / 448.0
                    P_fp8 = (P_seg / P_scale[:, None]).to(tl.float8e4nv)

                    acc_chunk += (
                        tl.dot(P_fp8, V_units).to(tl.float32) * P_scale[:, None]
                    )

                if g == 0:
                    acc0 += tl.where(active, acc_chunk, 0.0)
                if g == 1:
                    acc1 += tl.where(active, acc_chunk, 0.0)
                if g == 2:
                    acc2 += tl.where(active, acc_chunk, 0.0)
                if g == 3:
                    acc3 += tl.where(active, acc_chunk, 0.0)
                if g == 4:
                    acc4 += tl.where(active, acc_chunk, 0.0)
                if g == 5:
                    acc5 += tl.where(active, acc_chunk, 0.0)
                if g == 6:
                    acc6 += tl.where(active, acc_chunk, 0.0)
                if g == 7:
                    acc7 += tl.where(active, acc_chunk, 0.0)

        invL = 1.0 / tl.where(L > 0, L, 1.0)
        acc0 *= invL[:, None]
        acc1 *= invL[:, None]
        acc2 *= invL[:, None]
        acc3 *= invL[:, None]
        acc4 *= invL[:, None]
        acc5 *= invL[:, None]
        acc6 *= invL[:, None]
        acc7 *= invL[:, None]

        for g in tl.static_range(8):
            active = g < NUM_SCALES
            d0 = g * 32
            offs_d = d0 + offs_d32

            chunk = acc0
            if g == 1:
                chunk = acc1
            if g == 2:
                chunk = acc2
            if g == 3:
                chunk = acc3
            if g == 4:
                chunk = acc4
            if g == 5:
                chunk = acc5
            if g == 6:
                chunk = acc6
            if g == 7:
                chunk = acc7

            out_ptrs = (
                output_ptr
                + q_id * stride_q_t
                + q_head[:, None] * stride_q_h
                + offs_d[None, :]
            )
            tl.store(
                out_ptrs,
                chunk,
                mask=head_mask[:, None] & active & (offs_d[None, :] < HEAD_SIZE),
            )

    # -------------------------
    # Python reference helpers
    # -------------------------
    def e2m1_to_fp8_e4m3_ref(nib_u4: torch.Tensor) -> torch.Tensor:
        mag = nib_u4 & 0x7
        sign = (nib_u4 & 0x8) != 0
        lut = torch.tensor(
            [0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C],
            device=nib_u4.device,
            dtype=torch.uint8,
        )
        bits = lut[mag.long()]
        bits = bits | (sign.to(torch.uint8) << 7)
        return bits.view(torch.int8).view(torch.float8_e4m3fn)

    def dequant_nvfp4(
        packed_bytes: torch.Tensor, scales_u8: torch.Tensor
    ) -> torch.Tensor:
        low = packed_bytes & 0xF
        high = packed_bytes >> 4
        nibbles = torch.stack([low, high], dim=-1).reshape(
            packed_bytes.shape[0], packed_bytes.shape[1] * 2
        )
        fp8_vals = e2m1_to_fp8_e4m3_ref(nibbles).to(torch.float32)
        scales = torch.exp2(scales_u8.to(torch.float32) - 127.0)
        return fp8_vals * scales.repeat_interleave(32, dim=1)

    def quantize_to_nvfp4(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        values_f = values.to(torch.float32)
        blocks = values_f.reshape(values_f.shape[0], values_f.shape[1], NUM_SCALES, 32)
        abs_blocks = blocks.abs()
        max_abs = abs_blocks.amax(dim=-1)
        safe_max = torch.where(max_abs > 0, max_abs, torch.ones_like(max_abs))

        scale6 = torch.exp2(torch.ceil(torch.log2(safe_max / 6.0)))
        scale4 = torch.exp2(torch.ceil(torch.log2(safe_max / 4.0)))

        def quantize_with_scale(scale: torch.Tensor):
            norm = abs_blocks / scale.unsqueeze(-1)
            idx = torch.zeros_like(norm, dtype=torch.int64)
            idx += (norm >= 0.25).to(torch.int64)
            idx += (norm >= 0.75).to(torch.int64)
            idx += (norm >= 1.25).to(torch.int64)
            idx += (norm >= 1.75).to(torch.int64)
            idx += (norm >= 2.5).to(torch.int64)
            idx += (norm >= 3.5).to(torch.int64)
            idx += (norm >= 5.0).to(torch.int64)

            sign = (blocks < 0).to(torch.int64)
            nib = idx | (sign << 3)

            lut = torch.tensor(
                [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
                device=values.device,
                dtype=torch.float32,
            )
            deq = lut[idx] * scale.unsqueeze(-1)
            deq = torch.where(blocks < 0, -deq, deq)
            err = (blocks - deq).abs().sum(dim=-1)
            return nib, err

        nib6, err6 = quantize_with_scale(scale6)
        nib4, err4 = quantize_with_scale(scale4)
        use4 = err4 < err6

        scale = torch.where(use4, scale4, scale6)
        nib = torch.where(use4.unsqueeze(-1), nib4, nib6).to(torch.uint8)

        exp = torch.log2(scale)
        exp_u8 = torch.clamp(exp, -127.0, 128.0) + 127.0
        scale_u8 = exp_u8.to(torch.uint8)

        low = nib[..., 0::2]
        high = nib[..., 1::2]
        packed = low | (high << 4)
        packed = packed.reshape(values_f.shape[0], values_f.shape[1], DATA_BYTES)
        scales = scale_u8.reshape(values_f.shape[0], values_f.shape[1], NUM_SCALES)
        return packed, scales

    def build_compute_cache(cache: torch.Tensor, transpose: bool, fold_scales: bool):
        packed = cache[..., :DATA_BYTES].contiguous()
        scales_u8 = cache[..., DATA_BYTES : DATA_BYTES + NUM_SCALES].contiguous()

        low = packed & 0xF
        high = packed >> 4
        nibbles = torch.stack([low, high], dim=-1).reshape(
            packed.shape[0], packed.shape[1], packed.shape[2], HEAD_SIZE
        )

        units = e2m1_to_fp8_e4m3_ref(nibbles)
        if transpose:
            units = units.permute(0, 2, 3, 1).contiguous()
        else:
            units = units.contiguous()
        if fold_scales:
            units = build_scaled_cache(units, scales_u8, transpose)
        return units, scales_u8.contiguous()

    def build_compute_cache_triton(
        cache: torch.Tensor, transpose: bool, fold_scales: bool
    ):
        if transpose:
            units = torch.empty(
                (cache.shape[0], NUM_KV_HEADS, HEAD_SIZE, BLOCK_SIZE),
                device=cache.device,
                dtype=torch.float8_e4m3fn,
            )
        else:
            units = torch.empty(
                (cache.shape[0], BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE),
                device=cache.device,
                dtype=torch.float8_e4m3fn,
            )
        scales = torch.empty(
            (cache.shape[0], BLOCK_SIZE, NUM_KV_HEADS, NUM_SCALES),
            device=cache.device,
            dtype=torch.uint8,
        )
        grid = (cache.shape[0], NUM_KV_HEADS)
        kernel_nvfp4_build_compute_cache[grid](
            cache,
            units,
            scales,
            cache.stride(0),
            cache.stride(1),
            cache.stride(2),
            cache.stride(3),
            units.stride(0),
            units.stride(1),
            units.stride(2),
            units.stride(3),
            scales.stride(0),
            scales.stride(1),
            scales.stride(2),
            scales.stride(3),
            BLOCK_SIZE,
            HEAD_SIZE,
            transpose,
            fold_scales,
            num_warps=4,
            num_stages=2,
        )
        return units, scales

    def build_scaled_cache(
        units: torch.Tensor, scales_u8: torch.Tensor, transpose: bool
    ) -> torch.Tensor:
        scales = torch.exp2(scales_u8.to(torch.float32) - 127.0)
        if transpose:
            scales = scales.permute(0, 2, 1, 3)
            scales = scales.repeat_interleave(32, dim=-1)
            scales = scales.permute(0, 1, 3, 2)
        else:
            scales = scales.repeat_interleave(32, dim=-1)
        return (units.float() * scales).to(torch.float8_e4m3fn).contiguous()

    def build_q_cache(q: torch.Tensor):
        q_f = q.to(torch.float32)
        q_blocks = q_f.reshape(q.shape[0], q.shape[1], NUM_SCALES, 32)
        q_absmax = q_blocks.abs().amax(dim=-1)
        q_scale = torch.where(q_absmax > 0, q_absmax / 448.0, torch.ones_like(q_absmax))
        q_fp8 = (q_blocks / q_scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
        q_fp8 = q_fp8.reshape_as(q).contiguous()
        return q_fp8, q_scale.to(torch.float16).contiguous()

    # -------------------------
    # Test config: GPT-OSS-20B shape by default
    # -------------------------
    USE_GPT_OSS_20B_SHAPE = True

    if USE_GPT_OSS_20B_SHAPE:
        HEAD_SIZE = 64
        NUM_KV_HEADS = 8
        NUM_QUERIES_PER_KV = 8
        NUM_HEADS = NUM_KV_HEADS * NUM_QUERIES_PER_KV
    else:
        HEAD_SIZE = 128
        NUM_KV_HEADS = 8
        NUM_QUERIES_PER_KV = 16
        NUM_HEADS = NUM_KV_HEADS * NUM_QUERIES_PER_KV

    BLOCK_SIZE = 16
    BLOCK_H = 8 if USE_GPT_OSS_20B_SHAPE else 16
    TILE_SIZE = 64
    P_SEGMENT = 64
    BLOCK_Q = 32
    ROWS = BLOCK_Q * BLOCK_H
    NUM_WARPS = 8
    NUM_STAGES = 4

    NUM_SCALES = HEAD_SIZE // 32
    DATA_BYTES = HEAD_SIZE // 2
    SCALE_BYTES = NUM_SCALES
    PAD_BYTES = (4 - ((DATA_BYTES + SCALE_BYTES) % 4)) % 4
    ROW_BYTES = DATA_BYTES + SCALE_BYTES + PAD_BYTES

    SEQ_LEN = 2048
    device = "cuda"

    Q = torch.randn(
        (SEQ_LEN, NUM_HEADS, HEAD_SIZE), device=device, dtype=torch.bfloat16
    )

    nblk = (SEQ_LEN + BLOCK_SIZE - 1) // BLOCK_SIZE

    K_vals = torch.randn(
        (SEQ_LEN, NUM_KV_HEADS, HEAD_SIZE), device=device, dtype=torch.bfloat16
    )
    V_vals = torch.randn(
        (SEQ_LEN, NUM_KV_HEADS, HEAD_SIZE), device=device, dtype=torch.bfloat16
    )

    K_packed, K_scales = quantize_to_nvfp4(K_vals)
    V_packed, V_scales = quantize_to_nvfp4(V_vals)

    K_cache = torch.empty(
        (nblk, BLOCK_SIZE, NUM_KV_HEADS, ROW_BYTES),
        device=device,
        dtype=torch.uint8,
    )
    V_cache = torch.empty_like(K_cache)

    K_cache[..., :DATA_BYTES] = K_packed.reshape(
        nblk, BLOCK_SIZE, NUM_KV_HEADS, DATA_BYTES
    )
    K_cache[..., DATA_BYTES : DATA_BYTES + NUM_SCALES] = K_scales.reshape(
        nblk, BLOCK_SIZE, NUM_KV_HEADS, NUM_SCALES
    )
    if PAD_BYTES:
        K_cache[..., DATA_BYTES + NUM_SCALES :] = 0
    V_cache[..., :DATA_BYTES] = V_packed.reshape(
        nblk, BLOCK_SIZE, NUM_KV_HEADS, DATA_BYTES
    )
    V_cache[..., DATA_BYTES : DATA_BYTES + NUM_SCALES] = V_scales.reshape(
        nblk, BLOCK_SIZE, NUM_KV_HEADS, NUM_SCALES
    )
    if PAD_BYTES:
        V_cache[..., DATA_BYTES + NUM_SCALES :] = 0

    USE_COMPUTE_CACHE = True
    USE_TRITON_CACHE_BUILD = True
    USE_PERSISTENT_Q = True
    USE_FOLDED_SCALES = True
    USE_BF16_PV = False
    USE_FP8_P_TILE = True
    USE_K_SCALED_CACHE = USE_FOLDED_SCALES
    USE_V_SCALED_CACHE = USE_FOLDED_SCALES
    HOT_TOKENS = SEQ_LEN
    hot_blocks = (HOT_TOKENS + BLOCK_SIZE - 1) // BLOCK_SIZE
    HOT_BLOCK_START = max(nblk - hot_blocks, 0)
    USE_HOT_CACHE = HOT_TOKENS < SEQ_LEN
    if USE_COMPUTE_CACHE:
        if USE_HOT_CACHE and USE_FOLDED_SCALES:
            USE_FOLDED_SCALES = False
            USE_K_SCALED_CACHE = False
            USE_V_SCALED_CACHE = False
        if USE_FOLDED_SCALES:
            USE_K_SCALED_CACHE = True
            USE_V_SCALED_CACHE = True
            USE_FP8_P_TILE = True
            USE_BF16_PV = False
        Q_fp8, Q_scale = build_q_cache(Q)
        build_cache = (
            build_compute_cache_triton if USE_TRITON_CACHE_BUILD else build_compute_cache
        )
        if USE_V_SCALED_CACHE and not USE_FP8_P_TILE:
            USE_FP8_P_TILE = True
        if USE_BF16_PV:
            USE_FP8_P_TILE = False
            USE_V_SCALED_CACHE = False
        if USE_HOT_CACHE:
            K_units_cache, K_scale_cache = build_cache(
                K_cache[HOT_BLOCK_START:], True, USE_FOLDED_SCALES
            )
            V_units_cache, V_scale_cache = build_cache(
                V_cache[HOT_BLOCK_START:], False, USE_FOLDED_SCALES
            )
        else:
            K_units_cache, K_scale_cache = build_cache(K_cache, True, USE_FOLDED_SCALES)
            V_units_cache, V_scale_cache = build_cache(
                V_cache, False, USE_FOLDED_SCALES
            )
        if USE_K_SCALED_CACHE and not USE_FOLDED_SCALES:
            K_units_cache = build_scaled_cache(K_units_cache, K_scale_cache, True)
        if USE_V_SCALED_CACHE and not USE_FOLDED_SCALES:
            V_units_cache = build_scaled_cache(V_units_cache, V_scale_cache, False)

    # Reference dequant
    K_full = dequant_nvfp4(
        K_cache[..., :DATA_BYTES].reshape(-1, DATA_BYTES),
        K_cache[..., DATA_BYTES : DATA_BYTES + NUM_SCALES].reshape(-1, NUM_SCALES),
    ).reshape(nblk, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE)

    V_full = dequant_nvfp4(
        V_cache[..., :DATA_BYTES].reshape(-1, DATA_BYTES),
        V_cache[..., DATA_BYTES : DATA_BYTES + NUM_SCALES].reshape(-1, NUM_SCALES),
    ).reshape(nblk, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE)

    out = torch.zeros_like(Q)

    block_tables = torch.arange(nblk, device=device, dtype=torch.int32)
    seq_lens = torch.tensor([SEQ_LEN], device=device, dtype=torch.int32)

    HG = (NUM_QUERIES_PER_KV + BLOCK_H - 1) // BLOCK_H
    grid_token = (SEQ_LEN, NUM_KV_HEADS, HG)
    grid_q = ((SEQ_LEN + BLOCK_Q - 1) // BLOCK_Q, NUM_KV_HEADS, HG)

    scale_factor = 1.0 / (HEAD_SIZE**0.5)

    def run_kernel_config(
        tile_size: int,
        block_q: int,
        num_warps: int,
        num_stages: int,
    ) -> None:
        block_h = BLOCK_H
        rows = block_q * block_h
        p_segment = tile_size if USE_FP8_P_TILE else P_SEGMENT
        grid_token = (SEQ_LEN, NUM_KV_HEADS, HG)
        grid_q = ((SEQ_LEN + block_q - 1) // block_q, NUM_KV_HEADS, HG)

        if USE_COMPUTE_CACHE:
            if USE_HOT_CACHE:
                kernel_nvfp4_fp8tc_attention_hybrid[grid_token](
                    out,
                    Q_fp8,
                    Q_scale,
                    K_cache,
                    V_cache,
                    K_units_cache,
                    V_units_cache,
                    K_scale_cache,
                    V_scale_cache,
                    block_tables,
                    seq_lens,
                    HOT_BLOCK_START,
                    scale_factor,
                    NUM_HEADS,
                    NUM_KV_HEADS,
                    NUM_QUERIES_PER_KV,
                    HEAD_SIZE,
                    BLOCK_SIZE,
                    tile_size,
                    block_h,
                    p_segment,
                    USE_BF16_PV,
                    Q_fp8.stride(0),
                    Q_fp8.stride(1),
                    Q_scale.stride(0),
                    Q_scale.stride(1),
                    Q_scale.stride(2),
                    K_cache.stride(0),
                    K_cache.stride(1),
                    K_cache.stride(2),
                    K_cache.stride(3),
                    V_cache.stride(0),
                    V_cache.stride(1),
                    V_cache.stride(2),
                    V_cache.stride(3),
                    K_units_cache.stride(0),
                    K_units_cache.stride(1),
                    K_units_cache.stride(2),
                    K_units_cache.stride(3),
                    K_scale_cache.stride(0),
                    K_scale_cache.stride(1),
                    K_scale_cache.stride(2),
                    K_scale_cache.stride(3),
                    V_units_cache.stride(0),
                    V_units_cache.stride(1),
                    V_units_cache.stride(2),
                    V_units_cache.stride(3),
                    V_scale_cache.stride(0),
                    V_scale_cache.stride(1),
                    V_scale_cache.stride(2),
                    V_scale_cache.stride(3),
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
            else:
                if USE_PERSISTENT_Q:
                    kernel_persistent = (
                        kernel_nvfp4_fp8tc_attention_cache_persistent_h64
                        if HEAD_SIZE == 64
                        else kernel_nvfp4_fp8tc_attention_cache_persistent
                    )
                    kernel_persistent[grid_q](
                        out,
                        Q_fp8,
                        Q_scale,
                        K_units_cache,
                        V_units_cache,
                        K_scale_cache,
                        V_scale_cache,
                        block_tables,
                        seq_lens,
                        scale_factor,
                        NUM_HEADS,
                        NUM_KV_HEADS,
                        NUM_QUERIES_PER_KV,
                        HEAD_SIZE,
                        BLOCK_SIZE,
                        tile_size,
                        block_h,
                        block_q,
                        rows,
                        p_segment,
                        USE_BF16_PV,
                        USE_FP8_P_TILE,
                        USE_V_SCALED_CACHE,
                        USE_K_SCALED_CACHE,
                        Q_fp8.stride(0),
                        Q_fp8.stride(1),
                        Q_scale.stride(0),
                        Q_scale.stride(1),
                        Q_scale.stride(2),
                        K_units_cache.stride(0),
                        K_units_cache.stride(1),
                        K_units_cache.stride(2),
                        K_units_cache.stride(3),
                        K_scale_cache.stride(0),
                        K_scale_cache.stride(1),
                        K_scale_cache.stride(2),
                        K_scale_cache.stride(3),
                        V_units_cache.stride(0),
                        V_units_cache.stride(1),
                        V_units_cache.stride(2),
                        V_units_cache.stride(3),
                        V_scale_cache.stride(0),
                        V_scale_cache.stride(1),
                        V_scale_cache.stride(2),
                        V_scale_cache.stride(3),
                        num_warps=num_warps,
                        num_stages=num_stages,
                    )
                else:
                    kernel_nvfp4_fp8tc_attention_cache[grid_token](
                        out,
                        Q_fp8,
                        Q_scale,
                        K_units_cache,
                        V_units_cache,
                        K_scale_cache,
                        V_scale_cache,
                        block_tables,
                        seq_lens,
                        scale_factor,
                        NUM_HEADS,
                        NUM_KV_HEADS,
                        NUM_QUERIES_PER_KV,
                        HEAD_SIZE,
                        BLOCK_SIZE,
                        tile_size,
                        block_h,
                        p_segment,
                        USE_BF16_PV,
                        USE_FP8_P_TILE,
                        USE_V_SCALED_CACHE,
                        USE_K_SCALED_CACHE,
                        Q_fp8.stride(0),
                        Q_fp8.stride(1),
                        Q_scale.stride(0),
                        Q_scale.stride(1),
                        Q_scale.stride(2),
                        K_units_cache.stride(0),
                        K_units_cache.stride(1),
                        K_units_cache.stride(2),
                        K_units_cache.stride(3),
                        K_scale_cache.stride(0),
                        K_scale_cache.stride(1),
                        K_scale_cache.stride(2),
                        K_scale_cache.stride(3),
                        V_units_cache.stride(0),
                        V_units_cache.stride(1),
                        V_units_cache.stride(2),
                        V_units_cache.stride(3),
                        V_scale_cache.stride(0),
                        V_scale_cache.stride(1),
                        V_scale_cache.stride(2),
                        V_scale_cache.stride(3),
                        num_warps=num_warps,
                        num_stages=num_stages,
                    )
        else:
            kernel_nvfp4_fp8tc_attention[grid_token](
                out,
                Q,
                K_cache,
                V_cache,
                block_tables,
                seq_lens,
                scale_factor,
                NUM_HEADS,
                NUM_KV_HEADS,
                NUM_QUERIES_PER_KV,
                HEAD_SIZE,
                BLOCK_SIZE,
                tile_size,
                block_h,
                p_segment,
                Q.stride(0),
                Q.stride(1),
                K_cache.stride(0),
                K_cache.stride(1),
                K_cache.stride(2),
                K_cache.stride(3),
                V_cache.stride(0),
                V_cache.stride(1),
                V_cache.stride(2),
                V_cache.stride(3),
                num_warps=num_warps,
                num_stages=num_stages,
            )

    def run_kernel() -> None:
        run_kernel_config(TILE_SIZE, BLOCK_Q, NUM_WARPS, NUM_STAGES)

    USE_CONFIG_SWEEP = True
    SWEEP_ITERS = 30
    CONFIG_SWEEP = [
        (64, 32, 4, 3),
        (64, 32, 8, 4),
        (64, 64, 4, 3),
        (64, 64, 8, 3),
        (128, 32, 4, 3),
        (128, 32, 8, 3),
        (128, 64, 4, 3),
        (128, 64, 8, 3),
        (128, 64, 8, 4),
    ]
    if USE_CONFIG_SWEEP and USE_COMPUTE_CACHE and USE_PERSISTENT_Q and not USE_HOT_CACHE:
        best_latency = None
        best_config = None
        for tile_size, block_q, num_warps, num_stages in CONFIG_SWEEP:
            run_kernel_config(tile_size, block_q, num_warps, num_stages)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(SWEEP_ITERS):
                run_kernel_config(tile_size, block_q, num_warps, num_stages)
            torch.cuda.synchronize()
            latency_ms = (time.time() - t0) * 1000 / SWEEP_ITERS
            if best_latency is None or latency_ms < best_latency:
                best_latency = latency_ms
                best_config = (tile_size, block_q, num_warps, num_stages)
        TILE_SIZE, BLOCK_Q, NUM_WARPS, NUM_STAGES = best_config
        P_SEGMENT = TILE_SIZE if USE_FP8_P_TILE else P_SEGMENT
        ROWS = BLOCK_Q * BLOCK_H

    # Precompute per-token scales and units for FP8-aware reference
    K_scales = K_cache[
        ..., DATA_BYTES : DATA_BYTES + NUM_SCALES
    ].reshape(-1, NUM_KV_HEADS, NUM_SCALES)[
        :SEQ_LEN
    ]
    V_scales = V_cache[
        ..., DATA_BYTES : DATA_BYTES + NUM_SCALES
    ].reshape(-1, NUM_KV_HEADS, NUM_SCALES)[
        :SEQ_LEN
    ]
    K_scale_vals = torch.exp2(K_scales.to(torch.float32) - 127.0)
    V_scale_vals = torch.exp2(V_scales.to(torch.float32) - 127.0)

    K_seq = K_full.reshape(-1, NUM_KV_HEADS, HEAD_SIZE)[:SEQ_LEN].float()
    V_seq = V_full.reshape(-1, NUM_KV_HEADS, HEAD_SIZE)[:SEQ_LEN].float()
    K_units = K_seq / K_scale_vals.repeat_interleave(32, dim=-1)
    V_units = V_seq / V_scale_vals.repeat_interleave(32, dim=-1)

    def quantize_q_fp8(q: torch.Tensor) -> torch.Tensor:
        q_blocks = q.reshape(q.shape[0], NUM_SCALES, 32)
        q_absmax = q_blocks.abs().amax(dim=2)
        q_scale = torch.where(q_absmax > 0, q_absmax / 448.0, torch.ones_like(q_absmax))
        q_fp8 = (q_blocks / q_scale.unsqueeze(-1)).to(torch.float8_e4m3fn).float()
        return (q_fp8 * q_scale.unsqueeze(-1)).reshape(q.shape[0], HEAD_SIZE)

    def compute_ref_fp8(
        tile_size: int,
        p_segment: int,
        kvh: int,
        qh: torch.Tensor,
        kh: torch.Tensor,
    ):
        qh_q = quantize_q_fp8(qh)
        S_q = (qh_q @ kh[:32].T) * scale_factor
        S_q.masked_fill_(
            torch.triu(torch.ones((32, 32), device=device), diagonal=1).bool(),
            float("-inf"),
        )
        P_q = torch.softmax(S_q, dim=-1)

        P_pad = torch.zeros((32, tile_size), device=device, dtype=torch.float32)
        P_pad[:, :32] = P_q

        ref_fp8 = torch.zeros((32, HEAD_SIZE), device=device, dtype=torch.float32)
        for g in range(NUM_SCALES):
            v_scale = torch.ones(tile_size, device=device, dtype=torch.float32)
            v_scale[:32] = V_scale_vals[:32, kvh, g]
            v_units = torch.zeros((tile_size, 32), device=device, dtype=torch.float32)
            v_units[:32, :] = V_units[:32, kvh, g * 32 : (g + 1) * 32]

            P_scaled = P_pad * v_scale[None, :]
            acc = torch.zeros((32, 32), device=device, dtype=torch.float32)
            for t0 in range(0, tile_size, p_segment):
                p_seg = P_scaled[:, t0 : t0 + p_segment]
                v_seg = v_units[t0 : t0 + p_segment, :]
                p_max = p_seg.amax(dim=1)
                p_scale = torch.where(
                    p_max > 0, p_max / 448.0, torch.ones_like(p_max)
                )
                p_fp8 = (p_seg / p_scale[:, None]).to(torch.float8_e4m3fn).float()
                acc += (p_fp8 @ v_seg) * p_scale[:, None]
            ref_fp8[:, g * 32 : (g + 1) * 32] = acc

        return ref_fp8

    def compute_ref_fp8_tile(
        tile_size: int,
        kvh: int,
        qh: torch.Tensor,
        kh: torch.Tensor,
    ):
        qh_q = quantize_q_fp8(qh)
        S_q = (qh_q @ kh[:32].T) * scale_factor
        S_q.masked_fill_(
            torch.triu(torch.ones((32, 32), device=device), diagonal=1).bool(),
            float("-inf"),
        )
        P_q = torch.softmax(S_q, dim=-1)

        P_pad = torch.zeros((32, tile_size), device=device, dtype=torch.float32)
        P_pad[:, :32] = P_q

        p_max = P_pad.amax(dim=1)
        p_scale = torch.where(p_max > 0, p_max / 448.0, torch.ones_like(p_max))
        p_fp8 = (P_pad / p_scale[:, None]).to(torch.float8_e4m3fn).float()

        ref_fp8 = torch.zeros((32, HEAD_SIZE), device=device, dtype=torch.float32)
        for g in range(NUM_SCALES):
            v_scale = torch.ones(tile_size, device=device, dtype=torch.float32)
            v_scale[:32] = V_scale_vals[:32, kvh, g]
            v_units = torch.zeros((tile_size, 32), device=device, dtype=torch.float32)
            v_units[:32, :] = V_units[:32, kvh, g * 32 : (g + 1) * 32]
            v_scaled_fp8 = (v_units * v_scale[:, None]).to(torch.float8_e4m3fn).float()

            ref_fp8[:, g * 32 : (g + 1) * 32] = (
                p_fp8 @ v_scaled_fp8
            ) * p_scale[:, None]

        return ref_fp8

    print(
        "Selected kernel config: "
        f"tile={TILE_SIZE} pseg={P_SEGMENT} bq={BLOCK_Q} warps={NUM_WARPS} "
        f"stages={NUM_STAGES}"
    )
    print("Executing NVFP4 FP8-TC validator kernel...")
    run_kernel()

    # Reference check (first 32 tokens, first 16 heads)
    max_diff = 0.0
    max_diff_pvref = 0.0

    for h in range(min(NUM_HEADS, 16)):
        kvh = h // NUM_QUERIES_PER_KV
        kh = K_seq[:, kvh, :]
        vh = V_seq[:, kvh, :]
        qh = Q[:, h, :].float()

        S = (qh[:32] @ kh[:32].T) * scale_factor
        S.masked_fill_(
            torch.triu(torch.ones((32, 32), device=device), diagonal=1).bool(),
            float("-inf"),
        )
        P = torch.softmax(S, dim=-1)
        ref = P @ vh[:32]

        diff = (out[:32, h, :].float() - ref).abs().max().item()
        max_diff = max(max_diff, diff)

        if USE_BF16_PV:
            ref_bf16 = (P.to(torch.bfloat16) @ vh[:32].to(torch.bfloat16)).float()
            diff_pv = (out[:32, h, :].float() - ref_bf16).abs().max().item()
            max_diff_pvref = max(max_diff_pvref, diff_pv)
        elif USE_FP8_P_TILE:
            ref_fp8 = compute_ref_fp8_tile(TILE_SIZE, kvh, qh[:32], kh)
            diff_fp8 = (out[:32, h, :].float() - ref_fp8).abs().max().item()
            max_diff_pvref = max(max_diff_pvref, diff_fp8)
        else:
            # FP8-aware reference (matches kernel quantization)
            ref_fp8 = compute_ref_fp8(TILE_SIZE, P_SEGMENT, kvh, qh[:32], kh)

            diff_fp8 = (out[:32, h, :].float() - ref_fp8).abs().max().item()
            max_diff_pvref = max(max_diff_pvref, diff_fp8)

    print(f"Max Diff (vs FP32 ref): {max_diff:.6f}")
    if USE_BF16_PV:
        print(f"Max Diff (vs BF16-PV ref): {max_diff_pvref:.6f}")
    elif USE_FP8_P_TILE:
        print(f"Max Diff (vs FP8-tile ref): {max_diff_pvref:.6f}")
    else:
        print(f"Max Diff (vs FP8-quant ref): {max_diff_pvref:.6f}")

    # Benchmark
    iters = 200
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        run_kernel()
    torch.cuda.synchronize()
    latency_ms = (time.time() - t0) * 1000 / iters
    print(f"Kernel latency: {latency_ms:.3f} ms (avg over {iters})")

    # Effective FLOPs estimate (QK + PV only, causal)
    Lseq = SEQ_LEN
    effective_flops = 4.0 * NUM_HEADS * HEAD_SIZE * (Lseq * (Lseq + 1) / 2.0)
    tflops = (effective_flops / (latency_ms * 1e-3)) / 1e12
    print(f"Effective TFLOPS (QK+PV causal est.): {tflops:.2f}")

    # Very rough KV read bandwidth estimate
    row_bytes = DATA_BYTES + SCALE_BYTES + PAD_BYTES
    bytes_kv = 2.0 * NUM_KV_HEADS * row_bytes * (Lseq * (Lseq + 1) / 2.0)
    gbps = (bytes_kv / (latency_ms * 1e-3)) / 1e9
    print(f"Approx KV read bandwidth: {gbps:.1f} GB/s (very rough)")

    # With fixed scales=1.0 this should be stable; allow small tolerance for FP8 QK effects.
    if max_diff_pvref < 0.25:
        print("✅ NVFP4 FP8-TC validator PASS")
    else:
        print(
            "❌ NVFP4 FP8-TC validator FAIL (scale bytes are exp2 exponents; 127=1.0)"
        )


@app.local_entrypoint()
def main():
    test_correctness.remote()

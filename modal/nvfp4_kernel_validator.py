import modal

app = modal.App("nvfp4-fouroversix-fp8-tc")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu24.04", add_python="3.11")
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
)


@app.function(image=image, gpu="H100")
def test_correctness():
    import triton
    import triton.language as tl
    import torch
    import time

    @triton.jit
    def e2m1_to_fp8_e4m3(nibble):
        """
        FourOverSix correct E2M1 to FP8 E4M3 conversion.

        E2M1 format (NVFP4): bit 3=sign, bits 1-2=exponent, bit 0=mantissa
        FP8 E4M3 format: bit 7=sign, bits 3-6=exponent, bits 0-2=mantissa

        Conversion: new_exp = exp + 6 (bias adjustment), new_mant = mant << 2
        Special case: if exp=0 and mant=0 (true zero), result is zero
        """
        sign = (nibble >> 3) & 0x1
        exp = (nibble >> 1) & 0x3
        mant = nibble & 0x1

        is_zero = (exp == 0) & (mant == 0)
        new_exp = tl.where(is_zero, 0, (exp + 6) & 0xF)
        new_mant = tl.where(exp == 0, 0, mant << 2)

        bits = (sign << 7) | (new_exp << 3) | new_mant
        return bits.to(tl.int8).to(tl.float8e4nv, bitcast=True)

    @triton.jit
    def kernel_fouroversix_fp8(
        output_ptr,
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        block_tables_ptr,
        seq_lens_ptr,
        scale,
        num_heads: tl.constexpr,
        num_queries_per_kv: tl.constexpr,
        HEAD_SIZE: tl.constexpr,
        HEAD_SIZE_PADDED: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        TILE_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        stride_q_tokens: tl.int64,
        stride_q_heads: tl.int64,
        stride_k_cache_0: tl.int64,
        stride_k_cache_1: tl.int64,
        stride_k_cache_2: tl.int64,
        stride_k_cache_3: tl.int64,
        stride_v_cache_0: tl.int64,
        stride_v_cache_1: tl.int64,
        stride_v_cache_2: tl.int64,
        stride_v_cache_3: tl.int64,
    ):
        q_id = tl.program_id(0)
        kv_head_idx = tl.program_id(1)
        hg_idx = tl.program_id(2)

        offs_m = tl.arange(0, BLOCK_M)
        offs_d32 = tl.arange(0, 32)
        offs_t = tl.arange(0, TILE_SIZE)

        q_head = kv_head_idx * num_queries_per_kv + hg_idx * BLOCK_M + offs_m
        head_mask = q_head < (kv_head_idx * num_queries_per_kv + num_queries_per_kv)

        L = tl.zeros([BLOCK_M], dtype=tl.float32)
        M = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        # Accumulators for 128 head_dim (8 chunks of 16)
        acc0 = tl.zeros([BLOCK_M, 16], dtype=tl.float32)
        acc1 = tl.zeros([BLOCK_M, 16], dtype=tl.float32)
        acc2 = tl.zeros([BLOCK_M, 16], dtype=tl.float32)
        acc3 = tl.zeros([BLOCK_M, 16], dtype=tl.float32)
        acc4 = tl.zeros([BLOCK_M, 16], dtype=tl.float32)
        acc5 = tl.zeros([BLOCK_M, 16], dtype=tl.float32)
        acc6 = tl.zeros([BLOCK_M, 16], dtype=tl.float32)
        acc7 = tl.zeros([BLOCK_M, 16], dtype=tl.float32)

        seq_len = tl.load(seq_lens_ptr + 0)
        num_tiles = (seq_len + TILE_SIZE - 1) // TILE_SIZE

        for j in range(num_tiles):
            seq_offset = j * TILE_SIZE + offs_t
            tile_mask = seq_offset < seq_len
            physical_block_idx = tl.load(
                block_tables_ptr + seq_offset // BLOCK_SIZE
            ).to(tl.int64)

            DATA_BYTES: tl.constexpr = 64
            S_tile = tl.zeros((BLOCK_M, TILE_SIZE), dtype=tl.float32)

            for chunk_id in tl.static_range(8):
                d_start = chunk_id * 16
                # Hardware constraint: K >= 32 for FP8 TC.
                # We load 32 elements but mask the upper 16 to zero.
                # This makes the dot product mathematically equivalent to 16-element dot.
                offs_d32 = tl.arange(0, 32)

                q_off = (
                    q_id * stride_q_tokens
                    + q_head[:, None] * stride_q_heads
                    + (d_start + offs_d32)[None, :]
                )

                # Load Q: mask valid range AND force upper 16 to zero
                Q_c = tl.load(
                    query_ptr + q_off,
                    mask=head_mask[:, None]
                    & ((d_start + offs_d32)[None, :] < HEAD_SIZE)
                    & (offs_d32[None, :] < 16),
                    other=0.0,
                )

                # Dynamic Q quantization (per 16 elements - upper 16 are 0)
                Q_abs_max = tl.max(tl.abs(Q_c), axis=1)
                Q_log2_max = tl.where(
                    Q_abs_max > 0, tl.math.log2(Q_abs_max / 448.0 + 1e-12), -100.0
                )
                Q_exp = tl.math.ceil(Q_log2_max)
                Q_scale = tl.math.exp2(Q_exp)
                Q_inv_s = 1.0 / Q_scale
                Q_c_fp8 = (Q_c * Q_inv_s[:, None]).to(tl.float8e4nv)

                # Load K data (16 dims packed into 8 bytes)
                # We need to map 0..31 to byte offsets.
                # Lower 16 (0..15) -> bytes 0..7 (valid)
                # Upper 16 (16..31) -> bytes 8..15 (garbage, but masked out)
                k_byte_start = chunk_id * 8

                k_data_off = (
                    physical_block_idx[:, None] * stride_k_cache_0
                    + kv_head_idx * stride_k_cache_2
                    + (seq_offset % BLOCK_SIZE)[:, None] * stride_k_cache_1
                    + (k_byte_start + offs_d32[None, :] // 2) * stride_k_cache_3
                )

                # Load K: mask valid range AND force upper 16 to zero
                K_u8 = tl.load(
                    key_cache_ptr + k_data_off,
                    mask=tile_mask[:, None]
                    & ((d_start + offs_d32)[None, :] < HEAD_SIZE)
                    & (offs_d32[None, :] < 16),
                    other=0,
                ).to(tl.uint8)

                K_nibble = tl.where((offs_d32[None, :] & 1) == 0, K_u8 & 0xF, K_u8 >> 4)
                K_c_fp8 = e2m1_to_fp8_e4m3(K_nibble)
                K_c_fp8 = tl.trans(K_c_fp8)  # [32, TILE_SIZE]

                # Load K scale (1 scale byte for 16 dims)
                k_scale_off = (
                    physical_block_idx * stride_k_cache_0
                    + kv_head_idx * stride_k_cache_2
                    + (seq_offset % BLOCK_SIZE) * stride_k_cache_1
                    + (DATA_BYTES + chunk_id) * stride_k_cache_3
                )
                K_scale_u8 = tl.load(
                    key_cache_ptr + k_scale_off, mask=tile_mask, other=0
                ).to(tl.uint8)
                K_scale = (
                    K_scale_u8.to(tl.int8)
                    .to(tl.float8e4nv, bitcast=True)
                    .to(tl.float32)
                )

                S_unscaled = tl.dot(Q_c_fp8, K_c_fp8)
                combined_scale = Q_scale[:, None] * K_scale[None, :]
                S_tile += S_unscaled * combined_scale

            S_tile *= scale
            S_tile = tl.where(
                tile_mask[None, :] & head_mask[:, None] & (seq_offset[None, :] <= q_id),
                S_tile,
                float("-inf"),
            )

            m_j = tl.maximum(M, tl.max(S_tile, axis=1))
            P = tl.exp(S_tile - m_j[:, None])
            l_j = tl.sum(P, axis=1)
            alpha = tl.exp(M - m_j)

            acc0 = acc0 * alpha[:, None]
            acc1 = acc1 * alpha[:, None]
            acc2 = acc2 * alpha[:, None]
            acc3 = acc3 * alpha[:, None]
            acc4 = acc4 * alpha[:, None]
            acc5 = acc5 * alpha[:, None]
            acc6 = acc6 * alpha[:, None]
            acc7 = acc7 * alpha[:, None]

            L = L * alpha + l_j
            M = m_j

            P_bf16 = P.to(tl.bfloat16)

            # Accumulate V (8 individual 16-element dots)
            offs_v16 = tl.arange(0, 16)

            # Use a static loop for readability
            for v_chunk_id in tl.static_range(8):
                v_byte_start = v_chunk_id * 8
                v_off = (
                    physical_block_idx[:, None] * stride_v_cache_0
                    + kv_head_idx * stride_v_cache_2
                    + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
                    + (v_byte_start + (offs_v16[None, :] // 2)) * stride_v_cache_3
                )
                V_u8 = tl.load(
                    value_cache_ptr + v_off, mask=tile_mask[:, None], other=0
                ).to(tl.uint8)
                V_nib = tl.where((offs_v16[None, :] & 1) == 0, V_u8 & 0xF, V_u8 >> 4)
                V_fp8 = e2m1_to_fp8_e4m3(V_nib)

                v_s_off = (
                    physical_block_idx[:, None] * stride_v_cache_0
                    + kv_head_idx * stride_v_cache_2
                    + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
                    + (DATA_BYTES + v_chunk_id) * stride_v_cache_3
                )
                V_s = tl.load(
                    value_cache_ptr + v_s_off, mask=tile_mask[:, None], other=0
                ).to(tl.uint8)
                V_s = V_s.to(tl.int8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
                V_deq = (V_fp8.to(tl.float32) * V_s).to(tl.bfloat16)

                if v_chunk_id == 0:
                    acc0 += tl.dot(P_bf16, V_deq)
                if v_chunk_id == 1:
                    acc1 += tl.dot(P_bf16, V_deq)
                if v_chunk_id == 2:
                    acc2 += tl.dot(P_bf16, V_deq)
                if v_chunk_id == 3:
                    acc3 += tl.dot(P_bf16, V_deq)
                if v_chunk_id == 4:
                    acc4 += tl.dot(P_bf16, V_deq)
                if v_chunk_id == 5:
                    acc5 += tl.dot(P_bf16, V_deq)
                if v_chunk_id == 6:
                    acc6 += tl.dot(P_bf16, V_deq)
                if v_chunk_id == 7:
                    acc7 += tl.dot(P_bf16, V_deq)

        # Normalize and Store
        acc0 = acc0 / L[:, None]
        acc1 = acc1 / L[:, None]
        acc2 = acc2 / L[:, None]
        acc3 = acc3 / L[:, None]
        acc4 = acc4 / L[:, None]
        acc5 = acc5 / L[:, None]
        acc6 = acc6 / L[:, None]
        acc7 = acc7 / L[:, None]

        # Store acc0 (0-15)
        # acc0 is 16 dims.
        offs_d = tl.arange(0, 16)
        out_off = (
            q_id * stride_q_tokens + q_head[:, None] * stride_q_heads + offs_d[None, :]
        )
        tl.store(
            output_ptr + out_off,
            acc0,
            mask=(offs_d < HEAD_SIZE)[None, :] & head_mask[:, None],
        )

        # Store acc1 (16-31)
        offs_d = 16 + tl.arange(0, 16)
        out_off = (
            q_id * stride_q_tokens + q_head[:, None] * stride_q_heads + offs_d[None, :]
        )
        tl.store(
            output_ptr + out_off,
            acc1,
            mask=(offs_d < HEAD_SIZE)[None, :] & head_mask[:, None],
        )

        # Store acc2 (32-47)
        offs_d = 32 + tl.arange(0, 16)
        out_off = (
            q_id * stride_q_tokens + q_head[:, None] * stride_q_heads + offs_d[None, :]
        )
        tl.store(
            output_ptr + out_off,
            acc2,
            mask=(offs_d < HEAD_SIZE)[None, :] & head_mask[:, None],
        )

        # Store acc3 (48-63)
        offs_d = 48 + tl.arange(0, 16)
        out_off = (
            q_id * stride_q_tokens + q_head[:, None] * stride_q_heads + offs_d[None, :]
        )
        tl.store(
            output_ptr + out_off,
            acc3,
            mask=(offs_d < HEAD_SIZE)[None, :] & head_mask[:, None],
        )

        # Store acc4 (64-79)
        offs_d = 64 + tl.arange(0, 16)
        out_off = (
            q_id * stride_q_tokens + q_head[:, None] * stride_q_heads + offs_d[None, :]
        )
        tl.store(
            output_ptr + out_off,
            acc4,
            mask=(offs_d < HEAD_SIZE)[None, :] & head_mask[:, None],
        )

        # Store acc5 (80-95)
        offs_d = 80 + tl.arange(0, 16)
        out_off = (
            q_id * stride_q_tokens + q_head[:, None] * stride_q_heads + offs_d[None, :]
        )
        tl.store(
            output_ptr + out_off,
            acc5,
            mask=(offs_d < HEAD_SIZE)[None, :] & head_mask[:, None],
        )

        # Store acc6 (96-111)
        offs_d = 96 + tl.arange(0, 16)
        out_off = (
            q_id * stride_q_tokens + q_head[:, None] * stride_q_heads + offs_d[None, :]
        )
        tl.store(
            output_ptr + out_off,
            acc6,
            mask=(offs_d < HEAD_SIZE)[None, :] & head_mask[:, None],
        )

        # Store acc7 (112-127)
        offs_d = 112 + tl.arange(0, 16)
        out_off = (
            q_id * stride_q_tokens + q_head[:, None] * stride_q_heads + offs_d[None, :]
        )
        tl.store(
            output_ptr + out_off,
            acc7,
            mask=(offs_d < HEAD_SIZE)[None, :] & head_mask[:, None],
        )

    def convert_e2m1_to_fp8_e4m3_ref(x):
        sign = (x >> 3) & 0x1
        exp = (x >> 1) & 0x3
        mant = x & 0x1
        is_zero = (exp == 0) & (mant == 0)
        new_exp = torch.where(is_zero, torch.tensor(0, dtype=x.dtype), (exp + 6) & 0xF)
        new_mant = torch.where(exp == 0, torch.tensor(0, dtype=x.dtype), mant << 2)
        return (
            ((sign << 7) | (new_exp << 3) | new_mant)
            .view(torch.int8)
            .view(torch.float8_e4m3fn)
        )

    def dequantize_nvfp4_fouroversix(packed_data, scales_u8):
        N, packed_D = packed_data.shape
        low = packed_data & 0xF
        high = (packed_data >> 4) & 0xF
        nibbles = torch.stack([low, high], dim=-1).reshape(N, packed_D * 2)

        fp8_vals = convert_e2m1_to_fp8_e4m3_ref(nibbles).to(torch.float32)

        scales = scales_u8.view(torch.int8).view(torch.float8_e4m3fn).to(torch.float32)

        return fp8_vals * scales.repeat_interleave(16, dim=1)

    HEAD_SIZE = 128
    BLOCK_SIZE = 16
    TILE_SIZE = 32
    BLOCK_M = 16
    NUM_QUERIES_PER_KV = 16
    NUM_KV_HEADS = 8
    NUM_HEADS = NUM_KV_HEADS * NUM_QUERIES_PER_KV
    SEQ_LEN = 256  # Smaller for debugging
    device = "cuda"

    Q = torch.randn(
        (SEQ_LEN, NUM_HEADS, HEAD_SIZE), device=device, dtype=torch.bfloat16
    )
    K_cache = torch.randint(
        0,
        256,
        ((SEQ_LEN + BLOCK_SIZE - 1) // BLOCK_SIZE, BLOCK_SIZE, NUM_KV_HEADS, 72),
        device=device,
        dtype=torch.uint8,
    )
    V_cache = torch.randint(
        0,
        256,
        ((SEQ_LEN + BLOCK_SIZE - 1) // BLOCK_SIZE, BLOCK_SIZE, NUM_KV_HEADS, 72),
        device=device,
        dtype=torch.uint8,
    )

    K_full = dequantize_nvfp4_fouroversix(
        K_cache[:, :, :, :64].reshape(-1, 64), K_cache[:, :, :, 64:].reshape(-1, 8)
    ).reshape(-1, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE)
    V_full = dequantize_nvfp4_fouroversix(
        V_cache[:, :, :, :64].reshape(-1, 64), V_cache[:, :, :, 64:].reshape(-1, 8)
    ).reshape(-1, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE)

    out = torch.zeros_like(Q)
    block_tables = torch.arange(V_cache.shape[0], device=device).int()
    seq_lens = torch.tensor([SEQ_LEN], device=device, dtype=torch.int32)
    grid = (SEQ_LEN, NUM_KV_HEADS, (NUM_QUERIES_PER_KV + BLOCK_M - 1) // BLOCK_M)
    scale_factor = 1.0 / (HEAD_SIZE**0.5)

    print(f"Executing FOUROVERSIX FP8 TENSOR CORE Kernel...")
    kernel_fouroversix_fp8[grid](
        out,
        Q,
        K_cache,
        V_cache,
        block_tables,
        seq_lens,
        scale_factor,
        NUM_HEADS,
        NUM_QUERIES_PER_KV,
        HEAD_SIZE,
        HEAD_SIZE,
        BLOCK_SIZE,
        TILE_SIZE,
        BLOCK_M,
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
    )

    max_diff = 0.0
    for h in range(min(NUM_HEADS, 16)):
        qh = Q[:, h, :].float()
        kvh = h // NUM_QUERIES_PER_KV
        kh = K_full.permute(2, 0, 1, 3)[kvh].reshape(-1, HEAD_SIZE)[:SEQ_LEN, :].float()
        vh = V_full.permute(2, 0, 1, 3)[kvh].reshape(-1, HEAD_SIZE)[:SEQ_LEN, :].float()
        S = torch.matmul(qh[:32], kh[:32].T) * scale_factor
        S.masked_fill_(
            torch.tril(torch.ones((32, 32), device=device)) == 0, float("-inf")
        )
        P = torch.softmax(S, dim=-1)
        ref_h = torch.matmul(P, vh[:32])
        diff = (out[:32, h, :].float() - ref_h).abs().max().item()
        max_diff = max(max_diff, diff)

    print(f"Max Diff: {max_diff:.6f}")

    nb_iters = 100
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(nb_iters):
        kernel_fouroversix_fp8[grid](
            out,
            Q,
            K_cache,
            V_cache,
            block_tables,
            seq_lens,
            scale_factor,
            NUM_HEADS,
            NUM_QUERIES_PER_KV,
            HEAD_SIZE,
            HEAD_SIZE,
            BLOCK_SIZE,
            TILE_SIZE,
            BLOCK_M,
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
        )
    torch.cuda.synchronize()
    latency = (time.time() - start) / nb_iters

    total_flops = 4 * NUM_HEADS * HEAD_SIZE * (SEQ_LEN * (SEQ_LEN + 1) / 2)
    tflops = (total_flops / latency) / 1e12

    print(f"\n{'='*70}")
    print(f"FOUROVERSIX FP8 TENSOR CORE VALIDATION")
    print(f"{'='*70}")
    print(f"Approach: E2M1→FP8 E4M3 + FP8 TC + Manual scaling")
    print(f"Latency: {latency*1000:.3f} ms | TFLOPS: {tflops:.2f}")
    print(f"{'='*70}")

    if max_diff < 0.1:
        print("\n✅ FOUROVERSIX FP8 TC VALIDATED!")
    else:
        print(f"\n❌ FAILED: Max diff {max_diff:.6f}")


@app.local_entrypoint()
def main():
    test_correctness.remote()

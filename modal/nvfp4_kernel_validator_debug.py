import modal

app = modal.App("nvfp4-validator-debug")

# ----------------- Base Image Section (STRICT) -----------------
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
)


@app.function(image=image, gpu="H100")
def test_correctness():
    import triton
    import triton.language as tl
    import torch
    import time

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
    def kernel_simple_bf16_baseline(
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
        offs_d = tl.arange(0, HEAD_SIZE_PADDED)
        offs_t = tl.arange(0, TILE_SIZE)

        q_head = kv_head_idx * num_queries_per_kv + hg_idx * BLOCK_M + offs_m
        head_mask = q_head < (kv_head_idx * num_queries_per_kv + num_queries_per_kv)

        L = tl.zeros([BLOCK_M], dtype=tl.float32)
        M = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_SIZE_PADDED], dtype=tl.float32)

        seq_len = tl.load(seq_lens_ptr + 0)
        num_tiles = (seq_len + TILE_SIZE - 1) // TILE_SIZE

        # Load Q
        q_off = (
            q_id * stride_q_tokens + q_head[:, None] * stride_q_heads + offs_d[None, :]
        )
        Q = tl.load(
            query_ptr + q_off,
            mask=head_mask[:, None] & (offs_d[None, :] < HEAD_SIZE),
            other=0.0,
        )

        for j in range(num_tiles):
            seq_offset = j * TILE_SIZE + offs_t
            tile_mask = seq_offset < seq_len
            physical_block_idx = tl.load(
                block_tables_ptr + seq_offset // BLOCK_SIZE
            ).to(tl.int64)

            DATA_BYTES: tl.constexpr = 64

            # Load and dequantize K (simple path - no FP8 TC)
            K_deq = tl.zeros((TILE_SIZE, HEAD_SIZE_PADDED), dtype=tl.float32)
            for c_id in tl.static_range(4):
                d_start = c_id * 32
                offs_d32 = tl.arange(0, 32)
                k_off = (
                    physical_block_idx[None, :] * stride_k_cache_0
                    + kv_head_idx * stride_k_cache_2
                    + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
                    + (d_start // 2 + offs_d32[:, None] // 2) * stride_k_cache_3
                )
                K_u8 = tl.load(
                    key_cache_ptr + k_off,
                    mask=tile_mask[None, :]
                    & ((d_start + offs_d32)[:, None] < HEAD_SIZE),
                    other=0,
                ).to(tl.uint8)
                K_bits = tl.where((offs_d32[:, None] & 1) == 0, K_u8 & 0xF, K_u8 >> 4)
                k_s_off = (
                    physical_block_idx[:, None] * stride_k_cache_0
                    + kv_head_idx * stride_k_cache_2
                    + (seq_offset % BLOCK_SIZE)[:, None] * stride_k_cache_1
                    + (DATA_BYTES + c_id) * stride_k_cache_3
                )
                K_s = tl.math.exp2(
                    tl.load(
                        key_cache_ptr + k_s_off, mask=tile_mask[:, None], other=127
                    ).to(tl.float32)
                    - 127.0
                )
                K_deq_chunk = (
                    nvfp4_to_fp8_e4m3(K_bits).to(tl.float32) * K_s[None, :]
                ).to(tl.bfloat16)
                # Store into K_deq
                for d_i in tl.static_range(32):
                    K_deq = tl.where(
                        (offs_d[None, :] == (d_start + d_i)),
                        K_deq_chunk[d_i, :][None, :],
                        K_deq,
                    )

            # QK matmul
            S_tile = tl.dot(Q, tl.trans(K_deq)) * scale
            S_tile = tl.where(
                tile_mask[None, :] & head_mask[:, None] & (seq_offset[None, :] <= q_id),
                S_tile,
                float("-inf"),
            )

            # Softmax
            m_j = tl.maximum(M, tl.max(S_tile, axis=1))
            P = tl.exp(S_tile - m_j[:, None])
            l_j = tl.sum(P, axis=1)
            alpha = tl.exp(M - m_j)
            acc = acc * alpha[:, None]
            L = L * alpha + l_j
            M = m_j

            # Load and dequantize V
            V_deq = tl.zeros((TILE_SIZE, HEAD_SIZE_PADDED), dtype=tl.float32)
            for c_id in tl.static_range(4):
                d_start = c_id * 32
                offs_d32 = tl.arange(0, 32)
                v_off = (
                    physical_block_idx[:, None] * stride_v_cache_0
                    + kv_head_idx * stride_v_cache_2
                    + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
                    + (d_start // 2 + offs_d32[None, :] // 2) * stride_v_cache_3
                )
                V_u8 = tl.load(
                    value_cache_ptr + v_off,
                    mask=tile_mask[:, None]
                    & ((d_start + offs_d32)[None, :] < HEAD_SIZE),
                    other=0,
                ).to(tl.uint8)
                V_bits = tl.where((offs_d32[None, :] & 1) == 0, V_u8 & 0xF, V_u8 >> 4)
                v_s_off = (
                    physical_block_idx[:, None] * stride_v_cache_0
                    + kv_head_idx * stride_v_cache_2
                    + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
                    + (DATA_BYTES + c_id) * stride_v_cache_3
                )
                V_s = tl.math.exp2(
                    tl.load(
                        value_cache_ptr + v_s_off, mask=tile_mask[:, None], other=127
                    ).to(tl.float32)
                    - 127.0
                )
                V_deq_chunk = (nvfp4_to_fp8_e4m3(V_bits).to(tl.float32) * V_s).to(
                    tl.bfloat16
                )
                # Store into V_deq
                for d_i in tl.static_range(32):
                    V_deq = tl.where(
                        (offs_d[:, None] == (d_start + d_i)),
                        V_deq_chunk[:, d_i][:, None],
                        V_deq,
                    )

            # PV matmul
            acc += tl.dot(P.to(tl.bfloat16), V_deq).to(tl.float32)

        acc = acc / L[:, None]
        out_off = (
            q_id * stride_q_tokens + q_head[:, None] * stride_q_heads + offs_d[None, :]
        )
        tl.store(
            output_ptr + out_off,
            acc,
            mask=(offs_d < HEAD_SIZE)[None, :] & head_mask[:, None],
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
        return deq * torch.pow(2.0, scales.float() - 127.0).repeat_interleave(32, dim=1)

    HEAD_SIZE = 128
    BLOCK_SIZE = 16
    TILE_SIZE = 32
    BLOCK_M = 16
    NUM_QUERIES_PER_KV = 16
    NUM_KV_HEADS = 8
    NUM_HEADS = NUM_KV_HEADS * NUM_QUERIES_PER_KV
    SEQ_LEN = 128  # Smaller for debugging
    device = "cuda"

    Q = torch.randn(
        (SEQ_LEN, NUM_HEADS, HEAD_SIZE), device=device, dtype=torch.bfloat16
    )
    K_cache = torch.zeros(
        ((SEQ_LEN + BLOCK_SIZE - 1) // BLOCK_SIZE, BLOCK_SIZE, NUM_KV_HEADS, 68),
        device=device,
        dtype=torch.uint8,
    )
    V_cache = torch.zeros(
        ((SEQ_LEN + BLOCK_SIZE - 1) // BLOCK_SIZE, BLOCK_SIZE, NUM_KV_HEADS, 68),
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

    K_full = dequantize_nvfp4_simple(
        K_cache[:, :, :, :64].reshape(-1, 64), K_cache[:, :, :, 64:].reshape(-1, 4)
    ).reshape(-1, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE)
    V_full = dequantize_nvfp4_simple(
        V_cache[:, :, :, :64].reshape(-1, 64), V_cache[:, :, :, 64:].reshape(-1, 4)
    ).reshape(-1, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE)

    out = torch.zeros_like(Q)
    block_tables = torch.arange(V_cache.shape[0], device=device).int()
    seq_lens = torch.tensor([SEQ_LEN], device=device, dtype=torch.int32)
    grid = (SEQ_LEN, NUM_KV_HEADS, (NUM_QUERIES_PER_KV + BLOCK_M - 1) // BLOCK_M)
    scale_factor = 1.0 / (HEAD_SIZE**0.5)

    print(f"Executing Simple BF16 Baseline Kernel...")
    kernel_simple_bf16_baseline[grid](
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
    for h in range(NUM_HEADS):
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

    if max_diff < 0.01:
        print("\n✅ BASELINE VALIDATED! Dequantization is correct.")
    else:
        print(f"\n❌ FAILED: Max diff {max_diff:.6f} - dequantization issue")


@app.local_entrypoint()
def main():
    test_correctness.remote()

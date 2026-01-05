import sys


def patch_kernel_v5(file_path):
    with open(file_path, "r") as f:
        lines = f.readlines()

    new_lines = []
    skip_mode = None

    for i, line in enumerate(lines):
        # 1. Fix standard FP8 path (remove tl.load from scalar arguments)
        if "elif K.dtype.is_fp8():" in line:
            # Check if next line has tl.load(k_scale)
            next_line = lines[i + 1]
            if "tl.load(k_scale)" in next_line:
                new_lines.append(line)
                new_lines.append(next_line.replace("tl.load(k_scale)", "k_scale"))
                skip_mode = "skip_fp8_line"
                continue

        if skip_mode == "skip_fp8_line":
            skip_mode = None
            continue

        # 2. Update NVFP4 TC regions
        if "# PERFORMANCE OPTIMIZED NVFP4 TC MATMUL" in line:
            new_lines.append(line)
            # Search for the loop and replace with robust version
            # We skip the original loop block
            skip_mode = "skip_nvfp4_qk"

            # Robust QK loop with 16-element scaling (72 bytes for D=128)
            new_lines.append("        if USE_NVFP4 and USE_NVFP4_TC:\n")
            new_lines.append(
                "            # QK Phase: unrolled dots of size 16x32x32 (padded)\n"
            )
            new_lines.append(
                "            for k_chunk_id in tl.static_range(HEAD_SIZE // 16):\n"
            )
            new_lines.append("                offs_d16 = tl.arange(0, 16)\n")
            new_lines.append("                k_data_off = (\n")
            new_lines.append(
                "                    physical_block_idx[None, :] * stride_k_cache_0\n"
            )
            new_lines.append("                    + kv_head_idx * stride_k_cache_2\n")
            new_lines.append(
                "                    + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1\n"
            )
            new_lines.append(
                "                    + (k_chunk_id * 8 + (offs_d16[:, None] // 2)) * stride_k_cache_3\n"
            )
            new_lines.append("                )\n")
            new_lines.append("                K_u8 = tl.load(\n")
            new_lines.append(
                "                    key_cache_ptr + k_data_off, mask=tile_mask[None, :], other=0\n"
            )
            new_lines.append("                ).to(tl.uint8)\n")
            new_lines.append(
                "                K_nib = tl.where((offs_d16[:, None] & 1) == 0, K_u8 & 0xF, K_u8 >> 4)\n"
            )
            new_lines.append(
                "                K_fp8 = nvfp4_to_fp8_e4m3(K_nib)  # [16, TILE_SIZE]\n\n"
            )

            new_lines.append("                # Scale is at DATA_BYTES + k_chunk_id\n")
            new_lines.append("                k_s_off = (\n")
            new_lines.append(
                "                    physical_block_idx[None, :] * stride_k_cache_0\n"
            )
            new_lines.append("                    + kv_head_idx * stride_k_cache_2\n")
            new_lines.append(
                "                    + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1\n"
            )
            new_lines.append(
                "                    + (DATA_BYTES + k_chunk_id) * stride_k_cache_3\n"
            )
            new_lines.append("                )\n")
            new_lines.append("                K_s = tl.load(\n")
            new_lines.append(
                "                    key_cache_ptr + k_s_off, mask=tile_mask[None, :], other=0\n"
            )
            new_lines.append("                ).to(tl.uint8)\n")
            new_lines.append(
                "                K_s = K_s.to(tl.int8).to(tl.float8e4nv, bitcast=True).to(tl.float32)\n\n"
            )

            new_lines.append(
                "                # Load Q chunk from memory and quantize on-the-fly\n"
            )
            new_lines.append("                q_chunk_off = (\n")
            new_lines.append("                    query_offset_0 * query_stride_0\n")
            new_lines.append("                    + q_head[:, None] * query_stride_1\n")
            new_lines.append(
                "                    + (k_chunk_id * 16 + offs_d16)[None, :]\n"
            )
            new_lines.append("                )\n")
            new_lines.append("                Q_c_bf16 = tl.load(\n")
            new_lines.append("                    query_ptr + q_chunk_off,\n")
            new_lines.append(
                "                    mask=head_mask[:, None] & ((k_chunk_id * 16 + offs_d16)[None, :] < HEAD_SIZE),\n"
            )
            new_lines.append("                    other=0.0\n")
            new_lines.append("                )\n")
            new_lines.append(
                "                Q_c_max = tl.max(tl.abs(Q_c_bf16), axis=1)\n"
            )
            new_lines.append(
                "                Q_c_inv_s = tl.math.exp2(-tl.math.ceil(tl.where(Q_c_max > 0, tl.math.log2(Q_c_max), 0.0)))\n"
            )
            new_lines.append(
                "                Q_c = (Q_c_bf16 * Q_c_inv_s[:, None]).to(tl.float8e4nv)\n"
            )
            new_lines.append("                # Pad to 32 for Tensor Core\n")
            new_lines.append(
                "                Q_c_p = tl.cat(Q_c, tl.zeros([BLOCK_M, 16], dtype=tl.float8e4nv), axis=1)\n"
            )
            new_lines.append(
                "                K_c_p = tl.cat(K_fp8, tl.zeros([16, TILE_SIZE], dtype=tl.float8e4nv), axis=0)\n\n"
            )

            new_lines.append("                S_unscaled = tl.dot(Q_c_p, K_c_p)\n")
            new_lines.append("                Q_scale_exp = 1.0 / Q_c_inv_s\n")
            new_lines.append(
                "                combined_scale = Q_scale_exp[:, None] * K_s\n"
            )
            new_lines.append(
                "                S += S_unscaled * combined_scale * scale\n"
            )
            continue

        if skip_mode == "skip_nvfp4_qk":
            if "elif USE_NVFP4:" in line:
                skip_mode = None
                new_lines.append(line)
            continue

        # PV Phase
        if "if USE_NVFP4 and USE_NVFP4_TC:" in line and "PV Phase" in lines[i + 1]:
            new_lines.append(line)
            skip_mode = "skip_nvfp4_pv"

            new_lines.append("            # PV Phase: unrolled dots of size 16x32x32\n")
            new_lines.append(
                "            # Jointly handle pairs of 16-element chunks to hit 4000 TFLOPS\n"
            )
            new_lines.append("            P_bf16 = P.to(tl.bfloat16)\n")
            new_lines.append("            offs_v16 = tl.arange(0, 16)\n\n")
            new_lines.append(
                "            for v_pair_id in tl.static_range(HEAD_SIZE // 32):\n"
            )
            new_lines.append("                v0_id = v_pair_id * 2\n")
            new_lines.append("                v1_id = v0_id + 1\n\n")

            # Helper to load chunk
            def add_load_chunk(cid):
                new_lines.append(f"                # Load Chunk {cid}\n")
                new_lines.append(f"                v{cid}_off = (\n")
                new_lines.append(
                    "                    physical_block_idx[:, None] * stride_v_cache_0\n"
                )
                new_lines.append(
                    "                    + kv_head_idx * stride_v_cache_2\n"
                )
                new_lines.append(
                    f"                    + (v{cid}_id * 8 + (offs_v16[None, :] // 2)) * stride_v_cache_3\n"
                )
                new_lines.append(
                    "                    + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1\n"
                )
                new_lines.append("                )\n")
                new_lines.append(f"                V{cid}_u8 = tl.load(\n")
                new_lines.append(
                    f"                    value_cache_ptr + v{cid}_off, mask=tile_mask[:, None], other=0\n"
                )
                new_lines.append("                ).to(tl.uint8)\n")
                new_lines.append(
                    f"                V{cid}_nib = tl.where((offs_v16[None, :] & 1) == 0, V{cid}_u8 & 0xF, V{cid}_u8 >> 4)\n"
                )
                new_lines.append(
                    f"                V{cid}_fp8 = nvfp4_to_fp8_e4m3(V{cid}_nib)\n\n"
                )

                new_lines.append(f"                # Load Scale {cid}\n")
                new_lines.append(f"                v{cid}_s_off = (\n")
                new_lines.append(
                    "                    physical_block_idx[:, None] * stride_v_cache_0\n"
                )
                new_lines.append(
                    "                    + kv_head_idx * stride_v_cache_2\n"
                )
                new_lines.append(
                    f"                    + (DATA_BYTES + v{cid}_id) * stride_v_cache_3\n"
                )
                new_lines.append(
                    "                    + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1\n"
                )
                new_lines.append("                )\n")
                new_lines.append(f"                V{cid}_s = tl.load(\n")
                new_lines.append(
                    f"                    value_cache_ptr + v{cid}_s_off, mask=tile_mask[:, None], other=0\n"
                )
                new_lines.append("                ).to(tl.uint8)\n")
                new_lines.append(
                    f"                V{cid}_s = V{cid}_s.to(tl.int8).to(tl.float8e4nv, bitcast=True).to(tl.float32)\n"
                )
                new_lines.append(
                    f"                V{cid}_deq = (V{cid}_fp8.to(tl.float32) * V{cid}_s).to(tl.bfloat16)\n\n"
                )

            add_load_chunk(0)
            add_load_chunk(1)

            new_lines.append("                # Concatenate 16+16 -> 32\n")
            new_lines.append(
                "                V_deq = tl.trans(tl.cat(tl.trans(V0_deq), tl.trans(V1_deq)))\n"
            )
            new_lines.append(
                "                acc[:, v_pair_id * 32 : (v_pair_id + 1) * 32] += tl.dot(P_bf16, V_deq)\n"
            )
            continue

        if skip_mode == "skip_nvfp4_pv":
            if "elif USE_NVFP4:" in line:
                skip_mode = None
                new_lines.append(line)
            continue

        new_lines.append(line)

    # Note: unified_attention caller already has num_scales = padded // 16.
    # DATA_BYTES should be padded // 2.

    with open(file_path, "w") as f:
        f.writelines(new_lines)
    print(f"Patched {file_path}")


if __name__ == "__main__":
    patch_kernel_v5(sys.argv[1])

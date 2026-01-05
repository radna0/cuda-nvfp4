import sys

path = (
    "/home/kojoe/CUDA_nvfp4/vllm_drift/vllm/attention/ops/triton_unified_attention.py"
)
with open(path, "r") as f:
    content = f.read()

# 1. Update 2D Kernel
target2d = """                # Load Q chunk from memory to avoid unsupported register slicing
                offs_d16 = tl.arange(0, 16)
                q_chunk_off = (
                    query_offset_0 * query_stride_0
                    + q_head[:, None] * query_stride_1
                    + (k_chunk_id * 16 + offs_d16)[None, :]
                )
                Q_c_bf16 = tl.load(
                    query_ptr + q_chunk_off,
                    mask=head_mask[:, None] & ((k_chunk_id * 16 + offs_d16)[None, :] < HEAD_SIZE),
                    other=0.0
                )
                Q_c = (Q_c_bf16 * Q_inv_scale[:, k_chunk_id, None]).to(tl.float8e4nv)"""

replacement2d = """                # Load Q chunk from memory and quantize on-the-fly to avoid register slicing
                offs_d16 = tl.arange(0, 16)
                q_chunk_off = (
                    query_offset_0 * query_stride_0
                    + q_head[:, None] * query_stride_1
                    + (k_chunk_id * 16 + offs_d16)[None, :]
                )
                Q_c_bf16 = tl.load(
                    query_ptr + q_chunk_off,
                    mask=head_mask[:, None] & ((k_chunk_id * 16 + offs_d16)[None, :] < HEAD_SIZE),
                    other=0.0
                )
                Q_c_max = tl.max(tl.abs(Q_c_bf16), axis=1)
                Q_c_inv_s = tl.math.exp2(-tl.math.ceil(tl.where(Q_c_max > 0, tl.math.log2(Q_c_max), 0.0)))
                Q_c = (Q_c_bf16 * Q_c_inv_s[:, None]).to(tl.float8e4nv)"""

# 2. Update 3D Kernel
target3d = """                # Load Q chunk from memory to avoid unsupported register slicing
                offs_d16 = tl.arange(0, 16)
                q_chunk_off = (
                    query_offset_0 * query_stride_0
                    + q_head[:, None] * query_stride_1
                    + (k_chunk_id * 16 + offs_d16)[None, :]
                )
                Q_c_bf16 = tl.load(
                    query_ptr + q_chunk_off,
                    mask=head_mask[:, None] & ((k_chunk_id * 16 + offs_d16)[None, :] < HEAD_SIZE),
                    other=0.0
                )
                Q_c = (Q_c_bf16 * Q_inv_scale[:, k_chunk_id, None]).to(tl.float8e4nv)"""

replacement3d = """                # Load Q chunk from memory and quantize on-the-fly to avoid register slicing
                offs_d16 = tl.arange(0, 16)
                q_chunk_off = (
                    query_offset_0 * query_stride_0
                    + q_head[:, None] * query_stride_1
                    + (k_chunk_id * 16 + offs_d16)[None, :]
                )
                Q_c_bf16 = tl.load(
                    query_ptr + q_chunk_off,
                    mask=head_mask[:, None] & ((k_chunk_id * 16 + offs_d16)[None, :] < HEAD_SIZE),
                    other=0.0
                )
                Q_c_max = tl.max(tl.abs(Q_c_bf16), axis=1)
                Q_c_inv_s = tl.math.exp2(-tl.math.ceil(tl.where(Q_c_max > 0, tl.math.log2(Q_c_max), 0.0)))
                Q_c = (Q_c_bf16 * Q_c_inv_s[:, None]).to(tl.float8e4nv)"""

new_content = content.replace(target2d, replacement2d)
new_content = new_content.replace(target3d, replacement3d)

if new_content == content:
    print("FAILED to replace: Target not found")
    sys.exit(1)

with open(path, "w") as f:
    f.write(new_content)
print("SUCCESS: Patched on-the-fly Q quantization in both kernels")

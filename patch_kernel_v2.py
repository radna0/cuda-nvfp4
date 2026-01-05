import sys

path = (
    "/home/kojoe/CUDA_nvfp4/vllm_drift/vllm/attention/ops/triton_unified_attention.py"
)
with open(path, "r") as f:
    content = f.read()

# 1. Fix 2D Kernel
target2d = """                Q_c = Q_fp8[:, k_chunk_id * 16 : (k_chunk_id + 1) * 16]"""
replacement2d = """                # Load Q chunk from memory to avoid unsupported register slicing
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

# 2. Fix 3D Kernel (same target, slightly different logic in vLLM but target string matches)
target3d = """                # Use 2D slicing for unrolled loop stability
                Q_c = Q_fp8[:, k_chunk_id * 16 : (k_chunk_id + 1) * 16]"""
replacement3d = """                # Load Q chunk from memory to avoid unsupported register slicing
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

new_content = content.replace(target2d, replacement2d)
new_content = new_content.replace(target3d, replacement3d)

if new_content == content:
    print("FAILED to replace: Target not found")
    sys.exit(1)

with open(path, "w") as f:
    f.write(new_content)
print("SUCCESS: Patched Q-chunk loading in both kernels")

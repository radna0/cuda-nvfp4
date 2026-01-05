import sys

path = (
    "/home/kojoe/CUDA_nvfp4/vllm_drift/vllm/attention/ops/triton_unified_attention.py"
)
with open(path, "r") as f:
    content = f.read()

# 1. Update 2D Kernel
target2d = """                Q_c = (Q_c_bf16 * Q_c_inv_s[:, None]).to(tl.float8e4nv)
                Q_c_p = tl.zeros([BLOCK_M, 32], dtype=tl.float8e4nv)
                Q_c_p[:, :16] = Q_c
                K_c_p = tl.zeros([32, TILE_SIZE], dtype=tl.float8e4nv)
                K_c_p[:16, :] = K_fp8

                S_unscaled = tl.dot(Q_c_p, K_c_p)
                Q_scale_exp = tl.math.exp2(
                    Q_scale[:, k_chunk_id].to(tl.float32) - 127.0
                )"""

replacement2d = """                Q_c = (Q_c_bf16 * Q_c_inv_s[:, None]).to(tl.float8e4nv)
                # Use tl.cat instead of unsupported __setitem__
                Q_c_p = tl.cat(Q_c, tl.zeros([BLOCK_M, 16], dtype=tl.float8e4nv), axis=1)
                K_c_p = tl.cat(K_fp8, tl.zeros([16, TILE_SIZE], dtype=tl.float8e4nv), axis=0)

                S_unscaled = tl.dot(Q_c_p, K_c_p)
                # Use on-the-fly scale to match on-the-fly quantization
                Q_scale_exp = 1.0 / Q_c_inv_s"""

# 2. Update 3D Kernel
target3d = """                Q_c = (Q_c_bf16 * Q_c_inv_s[:, None]).to(tl.float8e4nv)
                Q_c_p = tl.zeros([BLOCK_M, 32], dtype=tl.float8e4nv)
                Q_c_p[:, :16] = Q_c

                K_c_p = tl.zeros([32, TILE_SIZE], dtype=tl.float8e4nv)
                K_c_p[:16, :] = K_fp8

                S_unscaled = tl.dot(Q_c_p, K_c_p)
                Q_scale_exp = tl.math.exp2(
                    Q_scale[:, k_chunk_id].to(tl.float32) - 127.0
                )"""

replacement3d = """                Q_c = (Q_c_bf16 * Q_c_inv_s[:, None]).to(tl.float8e4nv)
                # Use tl.cat instead of unsupported __setitem__
                Q_c_p = tl.cat(Q_c, tl.zeros([BLOCK_M, 16], dtype=tl.float8e4nv), axis=1)
                K_c_p = tl.cat(K_fp8, tl.zeros([16, TILE_SIZE], dtype=tl.float8e4nv), axis=0)

                S_unscaled = tl.dot(Q_c_p, K_c_p)
                # Use on-the-fly scale to match on-the-fly quantization
                Q_scale_exp = 1.0 / Q_c_inv_s"""

new_content = content.replace(target2d, replacement2d)
new_content = new_content.replace(target3d, replacement3d)

if new_content == content:
    print("FAILED to replace: Target not found")
    sys.exit(1)

with open(path, "w") as f:
    f.write(new_content)
print("SUCCESS: Patched tl.cat and on-the-fly scale in both kernels")

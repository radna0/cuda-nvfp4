import sys

path = (
    "/home/kojoe/CUDA_nvfp4/vllm_drift/vllm/attention/ops/triton_unified_attention.py"
)
with open(path, "r") as f:
    content = f.read()

target = """        Q_inv_scale = tl.math.exp2(127.0 - Q_scale_f)
        Q_fp8 = (Q * Q_inv_scale_full).to(tl.float8e4nv)"""

replacement = """        Q_inv_scale = tl.math.exp2(127.0 - Q_scale_f)
        Q_inv_scale_full = tl.reshape(
            tl.broadcast_to(Q_inv_scale[:, :, None], (BLOCK_M, Q_NUM_SCALES, 16)),
            (BLOCK_M, HEAD_SIZE_PADDED),
        )
        Q_fp8 = (Q * Q_inv_scale_full).to(tl.float8e4nv)"""

new_content = content.replace(target, replacement)
if new_content == content:
    print("FAILED to replace: Target not found")
    sys.exit(1)

with open(path, "w") as f:
    f.write(new_content)
print("SUCCESS: Patched both kernel locations")

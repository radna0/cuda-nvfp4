import sys


def patch_kernel_v8(file_path):
    with open(file_path, "r") as f:
        content = f.read()

    # 1. Fix tl.cat(..., axis=1) -> tl.join(...)
    content = content.replace(
        "tl.cat(Q_c, tl.zeros([BLOCK_M, 16], dtype=tl.float8e4nv), axis=1)",
        "tl.join(Q_c, tl.zeros([BLOCK_M, 16], dtype=tl.float8e4nv))",
    )

    # 2. Fix tl.cat(..., axis=0) -> tl.cat(...)
    content = content.replace(
        "tl.cat(K_fp8, tl.zeros([16, TILE_SIZE], dtype=tl.float8e4nv), axis=0)",
        "tl.cat(K_fp8, tl.zeros([16, TILE_SIZE], dtype=tl.float8e4nv))",
    )

    # 3. Fix line 613 (PV phase concatenation)
    content = content.replace(
        "V_deq = tl.trans(tl.cat(tl.trans(V0_deq), tl.trans(V1_deq)))",
        "V_deq = tl.join(V0_deq, V1_deq)",
    )

    # 4. Same for 3D kernel (if present with same pattern)
    # The patterns are identical in both kernels as I wrote them in v6.

    with open(file_path, "w") as f:
        f.write(content)
    print(f"Patched {file_path}")


if __name__ == "__main__":
    patch_kernel_v8(sys.argv[1])

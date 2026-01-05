import sys


def patch_file(filename):
    with open(filename, "r") as f:
        content = f.read()

    # Fix Q_c_p and K_c_p in 2D and 3D kernels to ensure they are 2D [M, 32]
    # Q_c_p = tl.join(Q_c, tl.zeros([BLOCK_M, 16], dtype=tl.float8e4nv))
    content = content.replace(
        "Q_c_p = tl.join(Q_c, tl.zeros([BLOCK_M, 16], dtype=tl.float8e4nv))",
        "Q_c_p = tl.reshape(tl.join(Q_c, tl.zeros([BLOCK_M, 16], dtype=tl.float8e4nv)), [BLOCK_M, 32])",
    )

    # K_c_p = tl.trans(tl.join(tl.trans(K_fp8), tl.trans(tl.zeros([16, TILE_SIZE], dtype=tl.float8e4nv))))
    # We need to reshape the result of tl.join BEFORE transposing to keep it [32, 32] -> [32, 32]
    # Note: tl.join(trans, trans) is [32, 16, 2]. Reshape it to [32, 32]. Then trans to [32, 32].
    content = content.replace(
        "K_c_p = tl.trans(tl.join(tl.trans(K_fp8), tl.trans(tl.zeros([16, TILE_SIZE], dtype=tl.float8e4nv))))",
        "K_c_p = tl.trans(tl.reshape(tl.join(tl.trans(K_fp8), tl.trans(tl.zeros([16, TILE_SIZE], dtype=tl.float8e4nv))), [TILE_SIZE, 32]))",
    )

    with open(filename, "w") as f:
        f.write(content)
    print(f"Patched {filename}")


if __name__ == "__main__":
    patch_file(sys.argv[1])

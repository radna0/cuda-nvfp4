import sys


def patch_kernel_v9(file_path):
    with open(file_path, "r") as f:
        content = f.read()

    # Fix K_c_p: tl.cat -> tl.trans(tl.join(tl.trans(K_fp8), tl.trans(zeros)))
    # This avoids the "reorder elements" error with tl.cat on axis 0
    content = content.replace(
        "K_c_p = tl.cat(K_fp8, tl.zeros([16, TILE_SIZE], dtype=tl.float8e4nv))",
        "K_c_p = tl.trans(tl.join(tl.trans(K_fp8), tl.trans(tl.zeros([16, TILE_SIZE], dtype=tl.float8e4nv))))",
    )

    with open(file_path, "w") as f:
        f.write(content)
    print(f"Patched {file_path}")


if __name__ == "__main__":
    patch_kernel_v9(sys.argv[1])

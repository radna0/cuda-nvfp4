import sys


def patch_file(filename):
    with open(filename, "r") as f:
        content = f.read()

    # Replace incorrect scaling dequantization (bitcast) with correct exponential scale
    # K_s = K_s.to(tl.int8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    # V0_s = V0_s.to(tl.int8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    # V1_s = V1_s.to(tl.int8).to(tl.float8e4nv, bitcast=True).to(tl.float32)

    # We can do a generic replacement for the pattern:
    # .to(tl.int8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    # -> .to(tl.float32).to(tl.math.exp2(X - 127.0))
    # But it's safer to be specific about the variables.

    old_pattern = ".to(tl.int8).to(tl.float8e4nv, bitcast=True).to(tl.float32)"

    # K_s fix
    content = content.replace(
        "K_s = K_s" + old_pattern, "K_s = tl.math.exp2(K_s.to(tl.float32) - 127.0)"
    )

    # V0_s fix
    content = content.replace(
        "V0_s = V0_s" + old_pattern, "V0_s = tl.math.exp2(V0_s.to(tl.float32) - 127.0)"
    )

    # V1_s fix
    content = content.replace(
        "V1_s = V1_s" + old_pattern, "V1_s = tl.math.exp2(V1_s.to(tl.float32) - 127.0)"
    )

    with open(filename, "w") as f:
        f.write(content)
    print(f"Patched {filename}")


if __name__ == "__main__":
    patch_file(sys.argv[1])

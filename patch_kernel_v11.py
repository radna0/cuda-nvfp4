import sys


def patch_file(filename):
    with open(filename, "r") as f:
        content = f.read()

    # Fix V_deq in both kernels
    # V_deq = tl.join(V0_deq, V1_deq)
    # V0_deq/V1_deq are [TILE_SIZE, 16] -> join is [TILE_SIZE, 32]
    content = content.replace(
        "V_deq = tl.join(V0_deq, V1_deq)",
        "V_deq = tl.reshape(tl.join(V0_deq, V1_deq), [TILE_SIZE, 32])",
    )

    with open(filename, "w") as f:
        f.write(content)
    print(f"Patched {filename}")


if __name__ == "__main__":
    patch_file(sys.argv[1])

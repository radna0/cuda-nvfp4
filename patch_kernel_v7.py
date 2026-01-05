import sys


def patch_kernel_v7(file_path):
    with open(file_path, "r") as f:
        lines = f.readlines()

    new_lines = []

    for i, line in enumerate(lines):
        # Fix the scalar load error I introduced in v6
        if "elif K.dtype.is_fp8():" in line:
            new_lines.append(line)
            # Find the S += line and restore tl.load(k_scale)
            next_line = lines[i + 1]
            if "k_scale * tl.dot" in next_line:
                new_lines.append(
                    next_line.replace("k_scale * tl.dot", "tl.load(k_scale) * tl.dot")
                )
                # Skip the next line in the loop
                continue

        # Or if it's already in the buffer (due to continue)
        if (
            i > 0
            and "elif K.dtype.is_fp8():" in lines[i - 1]
            and "k_scale * tl.dot" in line
        ):
            continue

        new_lines.append(line)

    with open(file_path, "w") as f:
        f.writelines(new_lines)
    print(f"Patched {file_path}")


if __name__ == "__main__":
    patch_kernel_v7(sys.argv[1])

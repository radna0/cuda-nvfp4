import torch
import triton
import triton.language as tl
import modal

app = modal.App("triton-probe")


@triton.jit
def probe_kernel(OUT_SHAPE):
    a = tl.zeros([16, 16], dtype=tl.float32)
    b = tl.zeros([16, 16], dtype=tl.float32)

    # Test join
    c_join = tl.join(a, b)
    # Test cat axis 0
    c_cat0 = tl.cat(a, b, can_reorder=True)

    # We can't easily print shapes, but we can try to use them in ways that reveal them
    # If c_join is 3D [16, 16, 2], this will fail if we treat it as 2D
    # or we can try to store its rank
    pass


@app.function(gpu="H100")
def run_probe():
    import triton.language as tl

    print(f"Triton version: {triton.__version__}")
    # We can't really run the kernel easily to get shapes back,
    # but we can check the docstrings or signatures if possible
    print(f"tl.join: {tl.join}")
    print(f"tl.cat: {tl.cat}")


if __name__ == "__main__":
    with app.run():
        run_probe.remote()

import modal

image = modal.Image.from_registry(
    "nvidia/cuda:12.8.0-devel-ubuntu24.04",
    add_python="3.11",
).run_commands(
    "pip install torch==2.9.0 triton --extra-index-url https://download.pytorch.org/whl/cu128"
)

app = modal.App("triton-diagnostic", image=image)


@app.function(gpu="H100")
def check_triton():
    import triton
    import triton.language as tl
    import inspect

    print(f"DEBUG: Triton version: {triton.__version__}")
    print(f"DEBUG: tl.dot_scaled exists: {hasattr(tl, 'dot_scaled')}")
    if hasattr(tl, "dot_scaled"):
        print(f"DEBUG: tl.dot_scaled signature: {inspect.signature(tl.dot_scaled)}")
        # Try a dummy call to see if it compiles
        try:

            @triton.jit
            def dummy_kernel(A, AS, B, BS, C):
                # Using dummy types for format strings
                tl.dot_scaled(A, AS, "e4m3", B, BS, "e4m3")

            print("✓ tl.dot_scaled successfully used in a JIT function")
        except Exception as e:
            print(f"✗ tl.dot_scaled JIT error: {e}")

    print(f"DEBUG: tl attributes: {[attr for attr in dir(tl) if 'dot' in attr]}")


if __name__ == "__main__":
    with app.run():
        check_triton.remote()

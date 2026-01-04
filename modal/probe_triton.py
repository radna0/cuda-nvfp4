import modal

# Triton 2.3.0 depends on numpy
image = modal.Image.debian_slim().pip_install("triton==2.3.0", "numpy")

app = modal.App("triton-probe", image=image)


@app.function(gpu="H100")
def probe_triton():
    import triton
    import triton.language as tl

    print(f"DEBUG: Triton version: {triton.__version__}")
    attrs = [attr for attr in dir(tl) if "float8" in attr or "fp8" in attr]
    print(f"DEBUG: Triton tl attributes: {attrs}")
    return attrs


if __name__ == "__main__":
    with app.run():
        probe_triton.remote()

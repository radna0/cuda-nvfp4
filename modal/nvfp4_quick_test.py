"""
NVFP4-only quality test for vLLM on Modal H100.
Tests ONLY NVFP4 KV cache to verify E2M1 dequantization fix.
"""

import modal

app = modal.App("nvfp4-quality-test")

vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch==2.9.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("vllm==0.13.0")
)

vllm_drift_volume = modal.Volume.from_local_dir(
    "/home/kojoe/CUDA_nvfp4/vllm_drift/vllm",
    condition=lambda pth: not pth.name.startswith("."),
)


@app.function(
    image=vllm_image,
    gpu="H100",
    timeout=600,
    volumes={"/root/vllm-drift-src": vllm_drift_volume},
)
def test_nvfp4_quality():
    import os
    import shutil
    import subprocess

    # Patch vLLM with drift code
    print("Patching vLLM site-packages with vllm-drift code...")
    src_dir = "/root/vllm-drift-src"
    dst_dir = "/usr/local/lib/python3.11/site-packages/vllm"

    if os.path.exists(src_dir):
        subprocess.run(["cp", "-r", src_dir, dst_dir], check=True)
        # Clear pycache
        subprocess.run(
            [
                "find",
                dst_dir,
                "-type",
                "d",
                "-name",
                "__pycache__",
                "-exec",
                "rm",
                "-rf",
                "{}",
                "+",
            ],
            check=False,
        )
        print("Patch complete. pycache cleared.")

    import vllm

    print(f"vLLM version: {vllm.__version__}")
    print(f"vLLM file: {vllm.__file__}")

    from vllm import LLM, SamplingParams

    # Test prompt
    prompt = "The theory of relativity, developed by Albert Einstein, is a fundamental theory in physics that describes the relationship between space, time, and gravity. It is divided into two parts: special relativity and general relativity."

    print("\n" + "=" * 60)
    print("Testing: NVFP4 KV Cache")
    print("=" * 60)

    os.environ["VLLM_ATTENTION_BACKEND"] = "TRITON_ATTN"

    llm = LLM(
        model="openai/gpt-oss-20b",
        trust_remote_code=True,
        dtype="bfloat16",
        kv_cache_dtype="nvfp4",
        max_model_len=4096,
        gpu_memory_utilization=0.85,
        disable_log_stats=True,
    )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=128,
        ignore_eos=False,
    )

    outputs = llm.generate([prompt], sampling_params)

    for output in outputs:
        generated_text = output.outputs[0].text
        print(f"\nNVFP4 Output:\n{generated_text}\n")

        # Check for garbage output
        if len(generated_text) < 50:
            print("⚠️  WARNING: Output too short!")
        elif "B55769" in generated_text or "http]" in generated_text:
            print("❌ FAILED: Garbage output detected!")
        else:
            print("✅ PASSED: Output looks coherent!")

    print("\n" + "=" * 60)
    print("NVFP4 Quality Test Complete")
    print("=" * 60)


@app.local_entrypoint()
def main():
    test_nvfp4_quality.remote()

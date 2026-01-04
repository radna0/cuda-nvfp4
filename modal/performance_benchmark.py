import modal
import os

# MANDATORY IMAGE CONFIGURATION
vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu24.04",
        add_python="3.11",
    )
    .apt_install("git")
    .run_commands("pip install --upgrade pip")
    .run_commands(
        "pip install torch==2.9.0 torchvision torchaudio triton --extra-index-url https://download.pytorch.org/whl/cu128"
    )
    .run_commands(
        "pip install flashinfer-python==0.5.3 flashinfer-cubin==0.5.3 flashinfer-jit-cache==0.5.3 --extra-index-url https://flashinfer.ai/whl/cu128"
    )
    .run_commands(
        "pip install 'transformers>=4.57.1,!=4.57.2' sentence-transformers numpy==2.2.0 pandas polars datasets==3.2.0 scipy 'openai-harmony>=0.0.8' sentencepiece protobuf msgspec"
    )
    .run_commands("pip install vllm==0.13.0")
    .run_commands(
        "pip install pybind11 ninja wheel setuptools"
    )  # Install build deps for vllm_nvfp4
    .add_local_dir(
        "/home/kojoe/CUDA_nvfp4/vllm_nvfp4",
        remote_path="/root/vllm_nvfp4",
        copy=True,
    )
    .run_commands(
        "PYTHONPATH=/root/vllm_nvfp4 cd /root/vllm_nvfp4 && CC=g++ CXX=g++ pip install . --no-build-isolation"
    )
    .add_local_dir(
        "/home/kojoe/CUDA_nvfp4/vllm_drift/vllm",
        remote_path="/root/vllm-drift-src",
        copy=True,
    )
    .run_commands(
        "cp -rfv /root/vllm-drift-src/* /usr/local/lib/python3.11/site-packages/vllm/"
    )
    .run_commands(
        "find /usr/local/lib/python3.11/site-packages/vllm -name '__pycache__' -type d -exec rm -rf {} +"
    )
    .env({"VLLM_USE_V1": "1"})
)

app = modal.App("vllm-performance-profile")

# Attach the volume containing model weights
model_volume = modal.Volume.from_name("gpt-oss-model-weights")


@app.function(
    gpu="H100", image=vllm_image, volumes={"/models": model_volume}, timeout=3600
)
def profile_performance(kv_cache_types=["nvfp4"], attention_backends=["FLASH_ATTN"]):
    import torch
    import os
    import time

    model_path = "/models/openai/gpt-oss-120b"
    print(f"Listing files in {model_path}:")
    try:
        print(os.listdir(model_path))
        if os.path.exists(os.path.join(model_path, "openai")):
            print(f"Listing files in {model_path}/openai:")
            print(os.listdir(os.path.join(model_path, "openai")))
    except Exception as e:
        print(f"Error listing files: {e}")

    from vllm import LLM, SamplingParams

    # os.environ["VLLM_LOGGING_LEVEL"] = "DEBUG"
    # os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

    # Proceeding with GPT-OSS-120B as confirmed by USER
    MODEL_PATH = "/models/openai/gpt-oss-120b"

    def run_benchmark(kv_type, backend=None):
        label = f"{kv_type} ({backend or 'AUTO'})"
        print(f"\n>>> BENCHMARKING: {label}")

        if backend:
            os.environ["VLLM_ATTENTION_BACKEND"] = backend
        else:
            os.environ.pop("VLLM_ATTENTION_BACKEND", None)

        try:
            llm = LLM(
                model=MODEL_PATH,
                kv_cache_dtype=kv_type,
                enforce_eager=False,  # CUDA GRAPHS ON!
                gpu_memory_utilization=0.9,
                max_model_len=1024,
                max_num_seqs=32,
                trust_remote_code=True,
            )

            # Use 16 parallel requests with 512 input tokens and 128 output tokens
            num_requests = 16
            input_len = 512
            output_len = 128

            prompt_tokens = [1, 2, 3, 4, 5] * 20  # 100 tokens
            prompts = [{"prompt_token_ids": prompt_tokens}] * num_requests
            sampling_params = SamplingParams(max_tokens=output_len, temperature=0.0)

            # Warmup
            print(">>> Warmup...")
            llm.generate(prompts[:1], sampling_params)

            # Benchmark
            print(">>> Running Benchmark...")
            start = time.perf_counter()
            outputs = llm.generate(prompts, sampling_params)
            end = time.perf_counter()

            total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
            duration = end - start
            tps = total_tokens / duration

            print(f"    Total Tokens: {total_tokens}")
            print(f"    Duration:     {duration:.2f} s")
            print(f"    Throughput:   {tps:.2f} tok/s")

            # Print first output for quality check
            sample_output = ""
            if outputs:
                sample_output = outputs[0].outputs[0].text
                print(f">>> Sample Output ({label}): {sample_output[:200]}...")

            del llm
            import gc

            gc.collect()
            torch.cuda.empty_cache()
            return tps, sample_output
        except Exception as e:
            print(f">>> {label} FAILED: {e}")
            import traceback

            traceback.print_exc()
            return None, None

    results_tps = {}
    results_out = {}

    # Run BF16 and NVFP4 for comparison
    results_tps["BF16"], results_out["BF16"] = run_benchmark("auto", "FLASH_ATTN")
    results_tps["NVFP4"], results_out["NVFP4"] = run_benchmark("nvfp4", "FLASH_ATTN")

    print("\n" + "=" * 60)
    print("FINAL SM90 PERFORMANCE PROFILE (GPT-OSS-120B)")
    print("=" * 60)

    # Calculate speedup
    bf16_tps = results_tps.get("BF16")
    nvfp4_tps = results_tps.get("NVFP4")

    for label in ["BF16", "NVFP4"]:
        tps = results_tps.get(label)
        out = results_out.get(label)
        if tps:
            print(f"{label:20}: {tps:8.2f} tok/s")
            print(f"    Sample Output: {out[:100]}...")
        else:
            print(f"{label:20}: FAILED")

    if bf16_tps and nvfp4_tps:
        speedup = (nvfp4_tps / bf16_tps - 1.0) * 100
        print(f"Speedup vs BF16     : {speedup:8.2f}%")

        # QUALITY CHECK: Compare outputs
        if results_out["BF16"] == results_out["NVFP4"]:
            print("QUALITY CHECK       : PASSED (Exact Parity)")
        else:
            print("QUALITY CHECK       : WARNING (Output Discrepancy)")
            import difflib

            diff = difflib.ndiff([results_out["BF16"]], [results_out["NVFP4"]])
            print(f"Difference: {''.join(diff)}")
    print("=" * 60)


if __name__ == "__main__":
    with app.run():
        profile_performance.remote()

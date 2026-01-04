import modal
import os

app = modal.App("nvfp4-performance-comparison")

image = (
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
    .run_commands("pip install pybind11 ninja wheel setuptools")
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


@app.function(
    image=image,
    gpu="H100",
    timeout=1200,
    volumes={
        "/models": modal.Volume.from_name(
            "gpt-oss-model-weights", create_if_missing=True
        ),
    },
)
def run_comparison():
    import torch
    import time
    from vllm import LLM, SamplingParams
    import gc

    def run_benchmark(kv_type):
        print(f"\nRunning benchmark for kv_cache_dtype={kv_type}")
        MODEL_PATH = "/models/openai/gpt-oss-120b"

        try:
            llm = LLM(
                model=MODEL_PATH,
                kv_cache_dtype=kv_type,
                enforce_eager=True,
                trust_remote_code=True,
                gpu_memory_utilization=0.9,
                max_model_len=1024,
                max_num_seqs=32,
            )

            prompts = ["Explain the importance of open source in AI development."] * 50
            sampling_params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=128)

            # Warmup
            llm.generate(prompts[:2], sampling_params)

            # Benchmark
            start = time.perf_counter()
            outputs = llm.generate(prompts, sampling_params)
            end = time.perf_counter()

            total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
            duration = end - start
            tps = total_tokens / duration

            print(f"[{kv_type}] Total Tokens: {total_tokens}")
            print(f"[{kv_type}] Duration:     {duration:.2f} s")
            print(f"[{kv_type}] Throughput:   {tps:.2f} tok/s")

            # Cleanup to avoid OOM for next run
            del llm
            gc.collect()
            torch.cuda.empty_cache()

            return tps
        except Exception as e:
            print(f"FAILED for {kv_type}: {e}")
            return None

    results = {}
    for kv in ["auto", "fp8", "nvfp4"]:
        results[kv] = run_benchmark(kv)

    print("\n" + "=" * 40)
    print("Summary Comparison")
    print("=" * 40)
    for kv, tps in results.items():
        if tps:
            print(f"{kv:10}: {tps:.2f} tok/s")
        else:
            print(f"{kv:10}: FAILED")


if __name__ == "__main__":
    with modal.enable_output():
        with app.run():
            run_comparison.remote()

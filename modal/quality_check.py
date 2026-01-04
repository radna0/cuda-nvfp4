import modal
import os

app = modal.App("nvfp4-quality-check")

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
def check_quality():
    import torch
    from vllm import LLM, SamplingParams

    print(">>> Starting Quality Check inside Modal function...")
    os.environ["VLLM_USE_V1"] = "1"

    MODEL_PATH = "/models/openai/gpt-oss-120b"

    # Define a fixed prompt (using token IDs)
    prompt_token_ids = [100, 101, 102, 103, 104]
    prompts = [{"prompt_token_ids": prompt_token_ids}]
    sampling_params = SamplingParams(max_tokens=20, temperature=0.0)

    def run_inference(kv_type):
        print(f"\n>>> Testing {kv_type}...")
        try:
            llm = LLM(
                model=MODEL_PATH,
                kv_cache_dtype=kv_type,
                enforce_eager=False,
                gpu_memory_utilization=0.9,
                max_model_len=32,
                max_num_batched_tokens=32,
                max_num_seqs=1,
                trust_remote_code=True,
                skip_tokenizer_init=True,
            )
            outputs = llm.generate(prompts, sampling_params)
            token_ids = outputs[0].outputs[0].token_ids
            print(f">>> {kv_type} Output Tokens: {token_ids}")

            del llm
            import gc

            gc.collect()
            torch.cuda.empty_cache()
            return token_ids
        except Exception as e:
            print(f">>> {kv_type} FAILED: {e}")
            import traceback

            traceback.print_exc()
            return None

    print(">>> Running BF16 (auto) inference...")
    bf16_tokens = run_inference("auto")

    print(">>> Running NVFP4 inference...")
    nvfp4_tokens = run_inference("nvfp4")

    print("\n>>> Comparison Summary:")
    if bf16_tokens and nvfp4_tokens:
        if bf16_tokens == nvfp4_tokens:
            print(">>> SUCCESS: Token IDs match exactly!")
        else:
            print(">>> FAILURE: Token IDs do not match!")
            print(f"BF16:  {bf16_tokens}")
            print(f"NVFP4: {nvfp4_tokens}")
    else:
        print(">>> ERROR: One or both runs failed.")


@app.local_entrypoint()
def main():
    check_quality.remote()


if __name__ == "__main__":
    main()

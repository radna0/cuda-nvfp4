"""
NVFP4 Standalone Quality Check
Runs only NVFP4 KV cache to verify text coherence after the 16-element group fix.
"""

import modal
import time

MODEL = "/models/openai/gpt-oss-20b"
APP_NAME = "nvfp4-solo-quality"
VLLM_DRIFT_SRC = "/home/kojoe/CUDA_nvfp4/vllm_drift/vllm"
VLLM_NVFP4_SRC = "/home/kojoe/CUDA_nvfp4/vllm_nvfp4"

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu24.04",
        add_python="3.11",
    )
    .apt_install("git", "build-essential", "clang", "python3-dev")
    .run_commands("pip install --upgrade pip")
    .run_commands(
        "pip install torch==2.9.0 torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu128"
    )
    .run_commands(
        "pip install flashinfer-python==0.5.3 flashinfer-cubin==0.5.3 flashinfer-jit-cache==0.5.3 --extra-index-url https://flashinfer.ai/whl/cu128"
    )
    .run_commands(
        "pip install 'transformers>=4.57.1,!=4.57.2' sentence-transformers numpy==2.2.0 pandas polars datasets==3.2.0 scipy 'openai-harmony>=0.0.8' sentencepiece protobuf msgspec ninja"
    )
    .run_commands("pip install vllm==0.13.0")
    .run_commands("pip install pybind11 cmake ninja")
    .run_commands("pip install -v 'git+https://github.com/triton-lang/triton.git@main'")
    .add_local_dir(
        VLLM_DRIFT_SRC,
        remote_path="/root/vllm-drift-src",
        copy=True,
    )
    .run_commands(
        "cp -rfv /root/vllm-drift-src/* /usr/local/lib/python3.11/site-packages/vllm/",
        "find /usr/local/lib/python3.11/site-packages/vllm -name '__pycache__' -type d -exec rm -rf {} +",
    )
    .add_local_dir(
        VLLM_NVFP4_SRC,
        remote_path="/root/vllm_nvfp4",
        copy=True,
        ignore=[".git"],
    )
    .run_commands(
        "cd /root/vllm_nvfp4 && CC=clang CXX=clang++ python3 setup.py install",
    )
)

app = modal.App(APP_NAME, image=image)

RELATIVITY_PROMPT = "Question: Explain Einstein's theory of special relativity. What are its two main postulates, and what are the key consequences like time dilation and length contraction?\n\nAnswer:"
THERMO_PROMPT = "Question: What are the three laws of thermodynamics? Explain each law briefly and give a real-world example for each.\n\nAnswer:"


@app.function(
    gpu="H100",
    timeout=1800,
    volumes={"/models": modal.Volume.from_name("gpt-oss-model-weights")},
    env={
        "VLLM_ATTENTION_BACKEND": "TRITON_ATTN",
        "HF_HUB_OFFLINE": "1",
    },
)
def run_nvfp4_only():
    import torch
    from vllm import LLM, SamplingParams
    import os
    import shutil

    # Clear Triton cache
    triton_cache = os.path.expanduser("~/.triton/cache")
    if os.path.exists(triton_cache):
        shutil.rmtree(triton_cache)

    print("=" * 80)
    print("NVFP4 STANDALONE QUALITY CHECK")
    print("=" * 80)

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=256,
        ignore_eos=False,
    )

    prompts = [RELATIVITY_PROMPT, THERMO_PROMPT]

    print(f"Initializing LLM with NVFP4 KV cache...")
    llm = LLM(
        model=MODEL,
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.90,
        max_model_len=1024,
        enforce_eager=False,
        kv_cache_dtype="nvfp4",
    )

    print("\nStarting Generation...")
    results = llm.generate(prompts, sampling_params)

    for i, output in enumerate(results):
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print("\n" + "=" * 40)
        print(f"PROMPT {i+1}:")
        print(prompt)
        print("-" * 40)
        print("NVFP4 OUTPUT:")
        print(generated_text)
        print("=" * 40)

    print(
        "\nVerification: Check if output is coherent and free of '1 1 1...' repetitions."
    )


@app.local_entrypoint()
def main():
    run_nvfp4_only.remote()

"""
NVFP4 Quality Comparison Test with Relativity Question
Compare outputs between BF16 and NVFP4 KV cache for the SAME prompt
Tests the 32-element scale alignment FP8 Tensor Core fix
"""

import modal
import time

# Use EXACT SAME image as nvfp4_only_benchmark.py
MODEL = "/models/openai/gpt-oss-20b"
APP_NAME = "nvfp4-quality-comparison"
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

# RELATIVITY QUESTION - tests scientific reasoning
RELATIVITY_PROMPT = """Question: Explain Einstein's theory of special relativity. What are its two main postulates, and what are the key consequences like time dilation and length contraction?

Answer:"""

# THERMODYNAMICS QUESTION - tests structured knowledge
THERMO_PROMPT = """Question: What are the three laws of thermodynamics? Explain each law briefly and give a real-world example for each.

Answer:"""


@app.function(
    gpu="H100",
    timeout=1800,
    volumes={"/models": modal.Volume.from_name("gpt-oss-model-weights-ads-70439")},
    env={
        "VLLM_ATTENTION_BACKEND": "TRITON_ATTN",
        "HF_HUB_OFFLINE": "1",
    },
)
def run_quality_comparison():
    import gc
    import torch
    import shutil
    import os
    from vllm import LLM, SamplingParams

    # Clear Triton cache
    triton_cache = os.path.expanduser("~/.triton/cache")
    if os.path.exists(triton_cache):
        shutil.rmtree(triton_cache)

    print("=" * 80)
    print("NVFP4 QUALITY COMPARISON (32-element Scale Alignment Fix)")
    print("=" * 80)

    results = {}

    try:
        # Common parameters - greedy for reproducibility
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=200,
            ignore_eos=True,
        )

        # Test with RELATIVITY question
        test_prompt = RELATIVITY_PROMPT
        print(f"\nTest Prompt:\n{test_prompt}\n")

        # ===== BF16 BASELINE =====
        print("\n" + "=" * 60)
        print("Testing: BF16 (Baseline)")
        print("=" * 60)
        print(f"Initializing LLM with model {MODEL} and dtype bfloat16...")

        llm_bf16 = LLM(
            model=MODEL,
            dtype="bfloat16",
            tensor_parallel_size=1,
            gpu_memory_utilization=0.85,
            max_model_len=512,
            enforce_eager=False,  # Use CUDA graphs for better performance
            kv_cache_dtype="auto",
        )
        print("LLM Initialized. Starting generation...")

        start = time.time()
        outputs = llm_bf16.generate([test_prompt], sampling_params)
        bf16_time = time.time() - start
        print(f"Generation complete in {bf16_time:.2f}s.")
        bf16_text = outputs[0].outputs[0].text
        bf16_tokens = len(outputs[0].outputs[0].token_ids)

        print(
            f"Tokens: {bf16_tokens}, Time: {bf16_time:.2f}s, Speed: {bf16_tokens/bf16_time:.2f} tok/s"
        )
        print(f"\n--- BF16 Output ---")
        print(bf16_text)
        print("--- End ---\n")

        results["BF16"] = {
            "text": bf16_text,
            "tokens": bf16_tokens,
            "time": bf16_time,
            "tps": bf16_tokens / bf16_time,
        }

        del llm_bf16
        gc.collect()
        torch.cuda.empty_cache()

        # ===== FP8 (vLLM's implementation) =====
        print("\n" + "=" * 60)
        print("Testing: FP8 (vLLM's FP8 KV Cache)")
        print("=" * 60)

        llm_fp8 = LLM(
            model=MODEL,
            dtype="bfloat16",
            tensor_parallel_size=1,
            gpu_memory_utilization=0.85,
            max_model_len=512,
            enforce_eager=False,
            kv_cache_dtype="fp8",
        )

        start = time.time()
        outputs = llm_fp8.generate([test_prompt], sampling_params)
        fp8_time = time.time() - start
        fp8_text = outputs[0].outputs[0].text
        fp8_tokens = len(outputs[0].outputs[0].token_ids)

        print(
            f"Tokens: {fp8_tokens}, Time: {fp8_time:.2f}s, Speed: {fp8_tokens/fp8_time:.2f} tok/s"
        )
        print(f"\n--- FP8 Output ---")
        print(fp8_text)
        print("--- End ---\n")

        results["FP8"] = {
            "text": fp8_text,
            "tokens": fp8_tokens,
            "time": fp8_time,
            "tps": fp8_tokens / fp8_time,
        }

        del llm_fp8
        gc.collect()
        torch.cuda.empty_cache()

        # ===== NVFP4 with FP8 Tensor Cores =====
        print("\n" + "=" * 60)
        print("Testing: NVFP4 (FP8 Tensor Cores with 4/6 Quantization)")
        print("=" * 60)

        llm_nvfp4 = LLM(
            model=MODEL,
            dtype="bfloat16",
            tensor_parallel_size=1,
            gpu_memory_utilization=0.85,
            max_model_len=512,
            enforce_eager=False,  # Use CUDA graphs for better performance
            kv_cache_dtype="nvfp4",
        )

        start = time.time()
        outputs = llm_nvfp4.generate([test_prompt], sampling_params)
        nvfp4_time = time.time() - start
        nvfp4_text = outputs[0].outputs[0].text
        nvfp4_tokens = len(outputs[0].outputs[0].token_ids)

        print(
            f"Tokens: {nvfp4_tokens}, Time: {nvfp4_time:.2f}s, Speed: {nvfp4_tokens/nvfp4_time:.2f} tok/s"
        )
        print(f"\n--- NVFP4 Output ---")
        print(nvfp4_text)
        print("--- End ---\n")

        results["NVFP4"] = {
            "text": nvfp4_text,
            "tokens": nvfp4_tokens,
            "time": nvfp4_time,
            "tps": nvfp4_tokens / nvfp4_time,
        }

        del llm_nvfp4
        gc.collect()
        torch.cuda.empty_cache()

        # ===== QUALITY ANALYSIS =====
        print("\n" + "=" * 80)
        print("QUALITY ANALYSIS - All KV Cache Types")
        print("=" * 80)

        # Word overlap vs BF16
        bf16_words = set(bf16_text.lower().split())
        fp8_words = set(fp8_text.lower().split())
        nvfp4_words = set(nvfp4_text.lower().split())

        fp8_overlap = (
            len(bf16_words & fp8_words) / max(len(bf16_words), len(fp8_words))
            if bf16_words and fp8_words
            else 0
        )
        nvfp4_overlap = (
            len(bf16_words & nvfp4_words) / max(len(bf16_words), len(nvfp4_words))
            if bf16_words and nvfp4_words
            else 0
        )

        print(f"\nWord Overlap vs BF16:")
        print(f"  FP8:   {fp8_overlap:.1%}")
        print(f"  NVFP4: {nvfp4_overlap:.1%}")

        # Check for key concepts (relativity)
        key_concepts = [
            "light",
            "speed",
            "time",
            "space",
            "dilation",
            "length",
            "contraction",
            "constant",
            "relativity",
        ]
        bf16_concepts = [c for c in key_concepts if c in bf16_text.lower()]
        fp8_concepts = [c for c in key_concepts if c in fp8_text.lower()]
        nvfp4_concepts = [c for c in key_concepts if c in nvfp4_text.lower()]

        print(f"\nKey Concepts Found:")
        print(f"  BF16:  {bf16_concepts}")
        print(f"  FP8:   {fp8_concepts}")
        print(f"  NVFP4: {nvfp4_concepts}")

        fp8_concept_overlap = len(set(bf16_concepts) & set(fp8_concepts)) / max(
            len(bf16_concepts), 1
        )
        nvfp4_concept_overlap = len(set(bf16_concepts) & set(nvfp4_concepts)) / max(
            len(bf16_concepts), 1
        )

        print(f"\nConcept Overlap vs BF16:")
        print(f"  FP8:   {fp8_concept_overlap:.1%}")
        print(f"  NVFP4: {nvfp4_concept_overlap:.1%}")

        # Check for garbage patterns
        def has_garbage_patterns(text):
            # Check for repetitive patterns
            words = text.split()
            if len(words) >= 3:
                for i in range(len(words) - 2):
                    if words[i] == words[i + 1] == words[i + 2]:
                        return True
            # Check for non-sensical high-frequency words
            word_counts = {}
            for w in words:
                word_counts[w] = word_counts.get(w, 0) + 1
            for w, count in word_counts.items():
                if (
                    count > len(words) * 0.2 and len(w) < 5
                ):  # >20% of output is same short word
                    return True
            return False

        bf16_garbage = has_garbage_patterns(bf16_text)
        fp8_garbage = has_garbage_patterns(fp8_text)
        nvfp4_garbage = has_garbage_patterns(nvfp4_text)

        print(f"\nGarbage Detection:")
        print(f"  BF16:  {'⚠️ DETECTED' if bf16_garbage else '✓ Clean'}")
        print(f"  FP8:   {'⚠️ DETECTED' if fp8_garbage else '✓ Clean'}")
        print(f"  NVFP4: {'⚠️ DETECTED' if nvfp4_garbage else '✓ Clean'}")

        # Final verdict
        print("\n" + "=" * 80)
        print("FINAL VERDICT - BF16 vs FP8 vs NVFP4")
        print("=" * 80)

        print(
            f"\n{'Cache Type':<10} {'Speed (tok/s)':<15} {'Word Overlap':<15} {'Concept Overlap':<18} {'Quality'}"
        )
        print("-" * 80)
        print(
            f"{'BF16':<10} {results['BF16']['tps']:<15.2f} {'baseline':<15} {'baseline':<18} {'✓ Clean' if not bf16_garbage else '⚠️ Issues'}"
        )
        print(
            f"{'FP8':<10} {results['FP8']['tps']:<15.2f} {fp8_overlap:<15.1%} {fp8_concept_overlap:<18.1%} {'✓ Clean' if not fp8_garbage else '⚠️ Issues'}"
        )
        print(
            f"{'NVFP4':<10} {results['NVFP4']['tps']:<15.2f} {nvfp4_overlap:<15.1%} {nvfp4_concept_overlap:<18.1%} {'✓ Clean' if not nvfp4_garbage else '⚠️ Issues'}"
        )

        # Performance analysis
        print(f"\n{'='*80}")
        print("PERFORMANCE ANALYSIS")
        print(f"{'='*80}")
        fp8_speedup = results["FP8"]["tps"] / results["BF16"]["tps"]
        nvfp4_speedup = results["NVFP4"]["tps"] / results["BF16"]["tps"]
        print(f"FP8 vs BF16:   {fp8_speedup:.2f}x speedup")
        print(f"NVFP4 vs BF16: {nvfp4_speedup:.2f}x speedup")

        if nvfp4_speedup > fp8_speedup:
            print(f"\n✅ NVFP4 is {nvfp4_speedup/fp8_speedup:.2f}x faster than FP8!")

        if not nvfp4_garbage and nvfp4_concept_overlap >= 0.7:
            print(
                f"\n✅ NVFP4 Quality: ACCEPTABLE ({nvfp4_concept_overlap:.1%} concept overlap)"
            )
        elif not nvfp4_garbage:
            print(
                f"\n⚠️ NVFP4 Quality: Coherent but differs from BF16 ({nvfp4_concept_overlap:.1%} concept overlap)"
            )
        else:
            print(f"\n❌ NVFP4 Quality: NEEDS WORK (garbage patterns detected)")

    except Exception as e:
        print(f"\nCRITICAL ERROR during execution: {e}")
        import traceback

        traceback.print_exc()
        raise e

    return results


@app.local_entrypoint()
def main():
    result = run_quality_comparison.remote()
    print(f"\nDone!")

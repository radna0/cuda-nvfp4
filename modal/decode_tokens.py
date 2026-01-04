import modal

app = modal.App("decode-tokens")

image = modal.Image.from_registry(
    "nvidia/cuda:12.8.0-devel-ubuntu24.04",
    add_python="3.11",
).run_commands("pip install transformers sentencepiece protobuf")


@app.function(
    image=image,
    volumes={
        "/models": modal.Volume.from_name("gpt-oss-model-weights"),
    },
)
def decode():
    from transformers import AutoTokenizer
    import os

    MODEL_PATH = "/models/openai/gpt-oss-120b"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    bf16_tokens = [172, 238, 235, 230] * 5
    nvfp4_tokens = [
        412,
        220,
        20,
        70,
        555,
        314,
        220,
        18,
        279,
        168394,
        198,
        354,
        4530,
        29,
        793,
        7,
        16,
        11,
        382,
        1172,
    ]

    print(f"BF16 decoded: {tokenizer.decode(bf16_tokens)}")
    print(f"NVFP4 decoded: {tokenizer.decode(nvfp4_tokens)}")

    # Also read config.json
    config_path = os.path.join(MODEL_PATH, "config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            print("\nConfig JSON:")
            print(f.read())
    else:
        print("\nConfig JSON not found!")


@app.local_entrypoint()
def main():
    decode.remote()

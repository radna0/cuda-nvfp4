import modal
import os

app = modal.App("list-models")


@app.function(
    volumes={
        "/models": modal.Volume.from_name(
            "gpt-oss-model-weights", create_if_missing=True
        ),
    },
)
def list_models():
    models = []
    for root, dirs, files in os.walk("/models"):
        if "config.json" in files:
            models.append(root)

    print("\n>>> Found Models:")
    for m in sorted(models):
        print(f" - {m}")
    return models


@app.local_entrypoint()
def main():
    list_models.remote()


if __name__ == "__main__":
    main()

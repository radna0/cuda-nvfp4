import modal
import os

app = modal.App("check-disk")


@app.function(
    volumes={
        "/models": modal.Volume.from_name(
            "gpt-oss-model-weights", create_if_missing=True
        ),
    },
)
def check():
    path = "/models/openai/gpt-oss-120b"
    if os.path.exists(path):
        os.system(f"du -sh {path}")
    else:
        print(f">>> {path} does not exist yet.")


if __name__ == "__main__":
    with modal.enable_output():
        with app.run():
            check.remote()

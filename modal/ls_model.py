import modal
import os

app = modal.App("ls-model")


@app.function(
    volumes={
        "/models": modal.Volume.from_name(
            "gpt-oss-model-weights", create_if_missing=True
        ),
    },
)
def ls():
    path = "/models/openai/gpt-oss-120b"
    if os.path.exists(path):
        os.system(f"ls -lhR {path}")
    else:
        print(f">>> {path} does not exist.")


if __name__ == "__main__":
    with modal.enable_output():
        with app.run():
            ls.remote()

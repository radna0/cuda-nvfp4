import modal
import os

app = modal.App("path-diagnostic-v2")


@app.function(
    volumes={"/models": modal.Volume.from_name("gpt-oss-model-weights-chiragop36")},
)
def check_paths():
    print("Listing /models/openai/gpt-oss-20b/ recursively:")
    for root, dirs, files in os.walk("/models/openai"):
        print(f"{root}/")
        for f in files:
            print(f"  {f}")


if __name__ == "__main__":
    with app.run():
        check_paths.remote()

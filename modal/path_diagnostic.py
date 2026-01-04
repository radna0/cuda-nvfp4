import modal
import os

app = modal.App("path-diagnostic")


@app.function(
    volumes={"/models": modal.Volume.from_name("gpt-oss-model-weights-chiragop36")},
)
def check_paths():
    print(f"Current working directory: {os.getcwd()}")
    print("Contents of /models:")
    for root, dirs, files in os.walk("/models"):
        level = root.replace("/models", "").count(os.sep)
        indent = " " * 4 * (level)
        print(f"{indent}{os.path.basename(root)}/")
        subindent = " " * 4 * (level + 1)
        for f in files[:5]:  # Limit output
            print(f"{subindent}{f}")
        if level > 2:
            break


if __name__ == "__main__":
    with app.run():
        check_paths.remote()

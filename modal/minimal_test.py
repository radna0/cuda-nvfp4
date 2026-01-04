import modal

app = modal.App("minimal-test")


@app.function()
def hello():
    print("Hello from Modal remote function!")
    return "SUCCESS"


@app.local_entrypoint()
def main():
    print("Local entrypoint: Calling remote function...")
    result = hello.remote()
    print(f"Local entrypoint: Remote function returned: {result}")


if __name__ == "__main__":
    main()

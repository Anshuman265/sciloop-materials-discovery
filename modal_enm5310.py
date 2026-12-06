
import modal
import subprocess
import time
import secrets
import os
import base64

app = modal.App("enm5310-jupyter")

# Persistent working storage
volume = modal.Volume.from_name(
    "enm5310-project-data",
    create_if_missing=True,
)

# Python environment
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "wget", "curl", "rclone")
    .pip_install(
        "torch",
        "torchvision",
        "duckdb==2.0.0",
        "numpy",
        "pandas",
        "pyarrow",
        "requests",
        "zstandard",
        "transformers==5.22.1",
        "sentence-transformers==6.2.0",
        "accelerate",
        "bitsandbytes==0.50.2",
        "pillow",
        "langchain==1.4.7",
        "langchain-core==1.7.3",
        "jupyterlab",
        "notebook",
        "ipykernel",
    )
)

@app.function(
    image=image,
    gpu="A100",
    cpu=8,
    memory=32768,
    timeout=86400,
    max_containers=1,
    volumes={"/workspace": volume},
    secrets=[modal.Secret.from_name("gdrive-rclone")],
)
def start_jupyter():

    port = 8888
    token = secrets.token_urlsafe(32)

    # Configure Google Drive
    config_b64 = os.environ["RCLONE_CONFIG_B64"]
    config_dir = os.path.expanduser("~/.config/rclone")
    os.makedirs(config_dir, exist_ok=True)

    config_path = os.path.join(config_dir, "rclone.conf")

    with open(config_path, "wb") as f:
        f.write(base64.b64decode(config_b64))

    # Project directories
    project = "/workspace/enm5310"

    for folder in ["data", "checkpoints", "outputs", "notebooks"]:
        os.makedirs(os.path.join(project, folder), exist_ok=True)

    os.chdir(project)

    # Verify GPU
    subprocess.run(
        [
            "python", "-c",
            "import torch; "
            "print('CUDA:', torch.cuda.is_available()); "
            "print('GPU:', torch.cuda.get_device_name(0))"
        ],
        check=True,
    )

    # Start Jupyter
    with modal.forward(port) as tunnel:

        print("\n" + "=" * 55)
        print("ENM5310 REMOTE JUPYTER")
        print("=" * 55)
        print("GPU: NVIDIA A100")
        print("Working directory:", project)
        print("Google Drive: gdrive:")
        print("\nVS CODE JUPYTER SERVER URL:")
        print(f"{tunnel.url}/?token={token}", flush=True)
        print("=" * 55)

        process = subprocess.Popen([
            "jupyter", "lab",
            "--ip=0.0.0.0",
            f"--port={port}",
            "--no-browser",
            "--allow-root",
            f"--ServerApp.token={token}",
            "--ServerApp.allow_origin=*",
            "--ServerApp.allow_remote_access=True",
            f"--ServerApp.root_dir={project}",
            "--ServerApp.port_retries=0",
        ])

        last_commit = time.time()

        try:
            while process.poll() is None:
                time.sleep(10)

                if time.time() - last_commit >= 300:
                    volume.commit()
                    print("Volume committed.", flush=True)
                    last_commit = time.time()

        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()

            volume.commit()
            print("Final volume commit completed.")

@app.local_entrypoint()
def main():
    print("Starting ENM5310 Modal A100...")
    start_jupyter.remote()

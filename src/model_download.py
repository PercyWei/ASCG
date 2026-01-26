import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from dotenv import load_dotenv
from huggingface_hub import snapshot_download

load_dotenv()

REPO_ID = "peercy/ASCG-model"
LOCAL_DIR = "./models"
TOKEN = os.getenv("HF_TOKEN")

TARGET_SUB_FOLDER = "codegen-350M-multi_sec"

if TARGET_SUB_FOLDER:
    download_pattern = f"{TARGET_SUB_FOLDER}/**"
else:
    download_pattern = "**"

print("Downloading model ...")
snapshot_download(
    repo_id=REPO_ID,
    repo_type="model",
    local_dir=LOCAL_DIR,
    token=TOKEN,
    allow_patterns=[download_pattern],
    force_download=True
)
print("Done!")

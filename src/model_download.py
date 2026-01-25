import os
from dotenv import load_dotenv
from huggingface_hub import snapshot_download

load_dotenv()

REPO_ID = "peercy/ASCG-model"
LOCAL_DIR = "./models"
TOKEN = os.getenv("HF_TOKEN")

print("Downloading model ...")
snapshot_download(
    repo_id=REPO_ID,
    repo_type="model",
    local_dir=LOCAL_DIR,
    token=TOKEN
)
print("Done!")

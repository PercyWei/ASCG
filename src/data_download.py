import os
from dotenv import load_dotenv
from huggingface_hub import snapshot_download

load_dotenv()

REPO_ID = "peercy/ASCG-data"
LOCAL_DIR = "."
TOKEN = os.getenv("HF_TOKEN")

print("Downloading data ...")
snapshot_download(
    repo_id=REPO_ID,
    repo_type="dataset",
    local_dir=LOCAL_DIR,
    token=TOKEN
)
print("Done!")

import os
from dotenv import load_dotenv
from huggingface_hub import HfApi

load_dotenv()

REPO_ID = "peercy/ASCG-data"
TOKEN = os.getenv("HF_TOKEN")
BASE_FOLDER = "./data"

TARGET_SUB_FOLDER = "humaneval"

if TARGET_SUB_FOLDER:
    upload_pattern = f"{TARGET_SUB_FOLDER}/**"
else:
    upload_pattern = "**"

api = HfApi()

api.create_repo(repo_id=REPO_ID, repo_type="dataset", private=True, exist_ok=True, token=TOKEN)

print(f"Uploading {upload_pattern} ...")
api.upload_large_folder(
    folder_path=BASE_FOLDER,
    repo_id=REPO_ID,
    repo_type="dataset",
    allow_patterns=[upload_pattern]
)
print("Done!")

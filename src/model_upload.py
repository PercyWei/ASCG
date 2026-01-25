import os
from dotenv import load_dotenv
from huggingface_hub import HfApi

load_dotenv()

REPO_ID = "peercy/ASCG-model"
TOKEN = os.getenv("HF_TOKEN")
BASE_FOLDER = "./models"

TARGET_SUB_FOLDER = ""

if TARGET_SUB_FOLDER:
    upload_pattern = f"{TARGET_SUB_FOLDER}/**"
else:
    upload_pattern = "**"

api = HfApi()

api.create_repo(repo_id=REPO_ID, repo_type="model", private=True, exist_ok=True, token=TOKEN)

print(f"Uploading {upload_pattern} ...")
api.upload_large_folder(
    folder_path=BASE_FOLDER,
    repo_id=REPO_ID,
    repo_type="model",
    allow_patterns=[upload_pattern]
)
print("Done!")

from pathlib import Path
from huggingface_hub import snapshot_download

# Dataset repository
DATASET_NAME = "theatticusproject/cuad-qa"

# Project root directory
ROOT_DIR = Path(__file__).resolve().parents[1]

# Raw dataset directory
DATA_DIR = ROOT_DIR / "data" / "raw" / "cuad_qa"

DATA_DIR.mkdir(parents=True, exist_ok=True)

# Download Parquet files
snapshot_download(
    repo_id=DATASET_NAME,
    repo_type="dataset",
    revision="refs/convert/parquet",
    allow_patterns=["*.parquet"],
    local_dir=str(DATA_DIR)
)

print("Download completed!")
print(f"Dataset location: {DATA_DIR}")
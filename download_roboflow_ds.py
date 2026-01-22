"""
Download Roboflow Indian Number Plate Dataset
==============================================
Downloads the dataset in YOLOv8 format to Dataset/DS5_Roboflow
"""

from roboflow import Roboflow
import shutil
from pathlib import Path

# API Key
API_KEY = "923IBfd7gyzoz2jTapfx"

# Download destination
DEST_DIR = Path("Dataset/DS5_Roboflow")

def main():
    print("=" * 50)
    print("  DOWNLOADING ROBOFLOW DATASET")
    print("=" * 50)
    
    # Initialize Roboflow
    rf = Roboflow(api_key=API_KEY)
    project = rf.workspace("indiannumberplatesdetection").project("indian-car-bike-number-plate")
    version = project.version(2)
    
    # Download in YOLOv8 format
    print("\nDownloading dataset...")
    dataset = version.download("yolov8")
    
    # Move to our Dataset folder
    downloaded_path = Path(dataset.location)
    print(f"\nDownloaded to: {downloaded_path}")
    
    # Copy to our destination
    if DEST_DIR.exists():
        print(f"Removing existing {DEST_DIR}...")
        shutil.rmtree(DEST_DIR)
    
    print(f"Moving to: {DEST_DIR}")
    shutil.copytree(downloaded_path, DEST_DIR)
    
    # Verify
    print("\n" + "=" * 50)
    print("  DOWNLOAD COMPLETE")
    print("=" * 50)
    
    for split in ["train", "valid", "test"]:
        img_path = DEST_DIR / split / "images"
        lbl_path = DEST_DIR / split / "labels"
        if img_path.exists():
            img_count = len(list(img_path.glob("*")))
            lbl_count = len(list(lbl_path.glob("*"))) if lbl_path.exists() else 0
            print(f"  {split}: {img_count} images, {lbl_count} labels")
    
    print(f"\nDataset ready at: {DEST_DIR.absolute()}")

if __name__ == "__main__":
    main()

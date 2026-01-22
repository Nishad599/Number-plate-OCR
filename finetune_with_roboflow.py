"""
Fine-tune License Plate Model with Roboflow DS5
================================================
Merges: MEGA_DATASET (DS1+DS2+DS3+DS4) + DS5 (Roboflow Indian)
Fine-tunes existing best.pt model

Run: python finetune_with_roboflow.py
"""

import shutil
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm
import yaml


# ============================================
# CONFIGURATION
# ============================================
CONFIG = {
    # Your existing best trained model (v2 from previous fine-tuning)
    "base_model": "runs/detect/license_plate_v2_indian/weights/best.pt",
    
    # Dataset paths
    "mega_dataset": "MEGA_DATASET",             # Previously merged dataset
    "ds5_path": "Dataset/DS5_Roboflow",         # NEW: Roboflow Indian dataset
    
    # Output
    "output_dataset": "MEGA_DATASET_V2",
    "output_model_name": "license_plate_v3_roboflow",
    
    # Training params for fine-tuning
    "epochs": 50,
    "batch": 16,
    "imgsz": 640,
    "lr0": 0.0005,         # Even lower LR for fine-tuning already good model
    "freeze": 10,          # Freeze first 10 layers
    "patience": 20,
}


def copy_dataset(src_images, src_labels, dst_images, dst_labels, prefix=""):
    """Copy images and labels to destination"""
    src_img_path = Path(src_images)
    src_lbl_path = Path(src_labels)
    dst_img_path = Path(dst_images)
    dst_lbl_path = Path(dst_labels)
    
    copied = 0
    
    if not src_img_path.exists():
        print(f"  Warning: {src_img_path} does not exist")
        return 0
    
    # Get all images
    images = list(src_img_path.glob("*.jpg")) + \
             list(src_img_path.glob("*.jpeg")) + \
             list(src_img_path.glob("*.png"))
    
    for img in tqdm(images, desc=f"  Copying {prefix}", leave=False):
        # Check if label exists
        label_file = src_lbl_path / f"{img.stem}.txt"
        
        if label_file.exists():
            # Create unique name with prefix
            new_name = f"{prefix}_{img.name}" if prefix else img.name
            new_label = f"{prefix}_{img.stem}.txt" if prefix else f"{img.stem}.txt"
            
            # Copy image
            shutil.copy(img, dst_img_path / new_name)
            
            # Copy label
            shutil.copy(label_file, dst_lbl_path / new_label)
            
            copied += 1
    
    return copied


def create_merged_dataset():
    """Create combined dataset: MEGA_DATASET + DS5"""
    
    print("\n" + "="*60)
    print("    CREATING MERGED DATASET (MEGA + ROBOFLOW)")
    print("="*60)
    
    output = Path(CONFIG["output_dataset"])
    
    # Create directory structure
    for split in ["train", "valid", "test"]:
        (output / split / "images").mkdir(parents=True, exist_ok=True)
        (output / split / "labels").mkdir(parents=True, exist_ok=True)
    
    stats = {"train": 0, "valid": 0, "test": 0}
    
    # ============================================
    # 1. Copy existing MEGA_DATASET
    # ============================================
    print("\n[1/2] Adding existing MEGA_DATASET...")
    
    mega = Path(CONFIG["mega_dataset"])
    
    for split in ["train", "valid", "test"]:
        src_img = mega / split / "images"
        src_lbl = mega / split / "labels"
        dst_img = output / split / "images"
        dst_lbl = output / split / "labels"
        
        if src_img.exists():
            count = copy_dataset(src_img, src_lbl, dst_img, dst_lbl, prefix="")
            stats[split] += count
            print(f"  {split}: {count} images")
    
    # ============================================
    # 2. Add DS5 (Roboflow Indian dataset)
    # ============================================
    print("\n[2/2] Adding DS5 (Roboflow Indian)...")
    
    ds5 = Path(CONFIG["ds5_path"])
    
    for split in ["train", "valid", "test"]:
        src_img = ds5 / split / "images"
        src_lbl = ds5 / split / "labels"
        dst_img = output / split / "images"
        dst_lbl = output / split / "labels"
        
        if src_img.exists():
            count = copy_dataset(src_img, src_lbl, dst_img, dst_lbl, prefix="ds5")
            stats[split] += count
            print(f"  {split}: {count} images")
    
    # ============================================
    # Create data.yaml
    # ============================================
    data_yaml = {
        "path": str(output.absolute()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 1,
        "names": ["License_Plate"]
    }
    
    yaml_path = output / "data.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    
    # ============================================
    # Print Summary
    # ============================================
    print("\n" + "="*60)
    print("    MERGED DATASET CREATED")
    print("="*60)
    print(f"\nLocation: {output.absolute()}")
    print(f"\nDataset Statistics:")
    print(f"  Train: {stats['train']} images")
    print(f"  Valid: {stats['valid']} images")
    print(f"  Test:  {stats['test']} images")
    print(f"  Total: {sum(stats.values())} images")
    print(f"\nConfig: {yaml_path}")
    
    return output, stats


def fine_tune_model():
    """Fine-tune existing model on merged dataset"""
    
    print("\n" + "="*60)
    print("    FINE-TUNING MODEL")
    print("="*60)
    
    # Load YOUR trained model
    print(f"\nLoading base model: {CONFIG['base_model']}")
    model = YOLO(CONFIG["base_model"])
    
    # Dataset path
    data_yaml = Path(CONFIG["output_dataset"]) / "data.yaml"
    
    print(f"Dataset: {data_yaml}")
    print(f"\nTraining Parameters:")
    print(f"  Epochs: {CONFIG['epochs']}")
    print(f"  Batch:  {CONFIG['batch']}")
    print(f"  LR:     {CONFIG['lr0']}")
    print(f"  Freeze: {CONFIG['freeze']} layers")
    
    # Fine-tune
    print("\n" + "-"*60)
    print("Starting fine-tuning...")
    print("-"*60 + "\n")
    
    results = model.train(
        data=str(data_yaml),
        epochs=CONFIG["epochs"],
        batch=CONFIG["batch"],
        imgsz=CONFIG["imgsz"],
        lr0=CONFIG["lr0"],
        lrf=0.01,
        freeze=CONFIG["freeze"],
        patience=CONFIG["patience"],
        optimizer="auto",
        amp=True,
        workers=0,              # Windows fix
        cache="disk",           # Memory fix
        project="runs/detect",
        name=CONFIG["output_model_name"],
        exist_ok=True,
        pretrained=True,
        verbose=True,
        save_period=10,
    )
    
    print("\n" + "="*60)
    print("    FINE-TUNING COMPLETE!")
    print("="*60)
    print(f"\nBest Model: runs/detect/{CONFIG['output_model_name']}/weights/best.pt")
    
    return results


def evaluate_on_ds3():
    """Quick evaluation on DS3"""
    print("\n" + "="*60)
    print("    EVALUATING ON DS3")
    print("="*60)
    
    model_path = f"runs/detect/{CONFIG['output_model_name']}/weights/best.pt"
    
    if not Path(model_path).exists():
        print(f"Model not found: {model_path}")
        return
    
    model = YOLO(model_path)
    
    # Run on DS3 images
    ds3_path = Path("Dataset/DS3/images")
    if not ds3_path.exists():
        print("DS3 images not found, skipping evaluation")
        return
        
    images = list(ds3_path.glob("*.png"))[:100]  # Test first 100
    
    detected = 0
    for img in tqdm(images, desc="Testing"):
        results = model(str(img), conf=0.5, verbose=False)
        if len(results[0].boxes) > 0:
            detected += 1
    
    detection_rate = detected / len(images) * 100
    
    print(f"\nDS3 Detection Rate: {detected}/{len(images)} = {detection_rate:.1f}%")
    print(f"(Previous v2 baseline: ~34.6%)")
    
    if detection_rate > 34.6:
        print(f"✅ Improvement: +{detection_rate - 34.6:.1f}%")
    
    return detection_rate


# ============================================
# MAIN
# ============================================
def main():
    print("\n" + "="*60)
    print("    LICENSE PLATE FINE-TUNING WITH ROBOFLOW DS5")
    print("="*60)
    print("\nThis script will:")
    print("  1. Merge MEGA_DATASET + DS5 (Roboflow Indian)")
    print("  2. Fine-tune your existing best.pt model")
    print("  3. Evaluate on DS3 Indian plates")
    
    # Check files exist
    print("\n" + "-"*60)
    print("Checking files...")
    print("-"*60)
    
    checks = [
        (CONFIG["base_model"], "Base model (v2)"),
        (CONFIG["mega_dataset"], "MEGA_DATASET"),
        (CONFIG["ds5_path"], "DS5 (Roboflow)"),
    ]
    
    all_ok = True
    for path, name in checks:
        exists = Path(path).exists()
        status = "✅" if exists else "❌"
        print(f"  {status} {name}: {path}")
        if not exists:
            all_ok = False
    
    if not all_ok:
        print("\n⚠️  Some paths don't exist. Please check CONFIG.")
        return
    
    # Confirm
    print("\n" + "-"*60)
    input("Press Enter to start (Ctrl+C to cancel)...")
    print("-"*60)
    
    # Step 1: Create merged dataset
    output_path, stats = create_merged_dataset()
    
    # Step 2: Fine-tune
    print("\n" + "-"*60)
    input("Dataset ready! Press Enter to start fine-tuning...")
    print("-"*60)
    
    fine_tune_model()
    
    # Step 3: Evaluate
    evaluate_on_ds3()
    
    print("\n" + "="*60)
    print("    ALL DONE!")
    print("="*60)
    print(f"\n📁 Dataset: {CONFIG['output_dataset']}/")
    print(f"🎯 Model: runs/detect/{CONFIG['output_model_name']}/weights/best.pt")
    print(f"\nNext steps:")
    print(f"  1. Test: python plate_recognizer.py --model runs/detect/{CONFIG['output_model_name']}/weights/best.pt")
    print(f"  2. Evaluate: python evaluate_ds3_v2.py (update model path)")


if __name__ == "__main__":
    main()

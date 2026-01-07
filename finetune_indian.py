"""
Complete Pipeline: Merge All Datasets + Fine-tune
==================================================
Combines: UNIFIED_DATASET (DS1+DS2) + DS4 (Kaggle Indian) + DS3 (Auto-annotated)
Fine-tunes existing best.pt model

Run: python finetune_indian.py
"""

import shutil
from pathlib import Path
from ultralytics import YOLO
import random
from tqdm import tqdm
import yaml


# ============================================
# CONFIGURATION
# ============================================
CONFIG = {
    # Your existing trained model
    "base_model": "runs/detect/license_plate_v1/weights/best.pt",
    
    # Dataset paths
    "unified_dataset": "UNIFIED_DATASET",      # DS1 + DS2 (already merged)
    "ds4_path": "Dataset/DS4",                  # Kaggle Indian dataset
    "ds3_images": "Dataset/DS3/images",         # For auto-annotation
    
    # Output
    "output_dataset": "MEGA_DATASET",
    "output_model_name": "license_plate_v2_indian",
    
    # Training params for fine-tuning
    "epochs": 50,
    "batch": 16,
    "imgsz": 640,
    "lr0": 0.001,          # Lower LR for fine-tuning
    "freeze": 10,          # Freeze first 10 layers
    "patience": 20,
    
    # Auto-annotation confidence
    "auto_annotate_conf": 0.3,
}


def count_files(directory, pattern="*"):
    """Count files in directory"""
    path = Path(directory)
    if path.exists():
        return len(list(path.glob(pattern)))
    return 0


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


def auto_annotate_ds3(model, ds3_images, output_images, output_labels, conf=0.3):
    """Auto-annotate DS3 images using existing model"""
    import cv2
    
    src_path = Path(ds3_images)
    dst_img_path = Path(output_images)
    dst_lbl_path = Path(output_labels)
    
    images = list(src_path.glob("*.png")) + \
             list(src_path.glob("*.jpg")) + \
             list(src_path.glob("*.jpeg"))
    
    annotated = 0
    
    print(f"\n  Auto-annotating {len(images)} DS3 images...")
    
    for img_path in tqdm(images, desc="  Auto-annotating DS3"):
        # Run detection
        results = model(str(img_path), conf=conf, verbose=False)
        
        if len(results[0].boxes) > 0:
            # Get image dimensions
            img = cv2.imread(str(img_path))
            img_h, img_w = img.shape[:2]
            
            # Create label file
            annotations = []
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # Convert to YOLO format
                x_center = ((x1 + x2) / 2) / img_w
                y_center = ((y1 + y2) / 2) / img_h
                width = (x2 - x1) / img_w
                height = (y2 - y1) / img_h
                
                annotations.append(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
            
            # Save image and label
            new_name = f"ds3_{img_path.name}"
            shutil.copy(img_path, dst_img_path / new_name)
            
            label_name = f"ds3_{img_path.stem}.txt"
            with open(dst_lbl_path / label_name, 'w') as f:
                f.write('\n'.join(annotations))
            
            annotated += 1
    
    return annotated


def create_mega_dataset():
    """Create combined dataset from all sources"""
    
    print("\n" + "="*60)
    print("    CREATING MEGA DATASET")
    print("="*60)
    
    output = Path(CONFIG["output_dataset"])
    
    # Create directory structure
    for split in ["train", "valid", "test"]:
        (output / split / "images").mkdir(parents=True, exist_ok=True)
        (output / split / "labels").mkdir(parents=True, exist_ok=True)
    
    stats = {"train": 0, "valid": 0, "test": 0}
    
    # ============================================
    # 1. Copy UNIFIED_DATASET (DS1 + DS2)
    # ============================================
    print("\n[1/3] Adding UNIFIED_DATASET (DS1 + DS2)...")
    
    unified = Path(CONFIG["unified_dataset"])
    
    for split in ["train", "valid", "test"]:
        src_img = unified / split / "images"
        src_lbl = unified / split / "labels"
        dst_img = output / split / "images"
        dst_lbl = output / split / "labels"
        
        if src_img.exists():
            count = copy_dataset(src_img, src_lbl, dst_img, dst_lbl, prefix="unified")
            stats[split] += count
            print(f"  {split}: {count} images")
    
    # ============================================
    # 2. Copy DS4 (Kaggle Indian)
    # ============================================
    print("\n[2/3] Adding DS4 (Kaggle Indian Dataset)...")
    
    ds4 = Path(CONFIG["ds4_path"])
    
    for split in ["train", "valid", "test"]:
        src_img = ds4 / split / "images"
        src_lbl = ds4 / split / "labels"
        dst_img = output / split / "images"
        dst_lbl = output / split / "labels"
        
        if src_img.exists():
            count = copy_dataset(src_img, src_lbl, dst_img, dst_lbl, prefix="ds4")
            stats[split] += count
            print(f"  {split}: {count} images")
    
    # ============================================
    # 3. Auto-annotate DS3 and add to training
    # ============================================
    print("\n[3/3] Auto-annotating DS3 (Indian plates)...")
    
    ds3_path = Path(CONFIG["ds3_images"])
    
    if ds3_path.exists():
        # Load model for auto-annotation
        print("  Loading model for auto-annotation...")
        model = YOLO(CONFIG["base_model"])
        
        # Auto-annotate and add to training set
        count = auto_annotate_ds3(
            model,
            ds3_path,
            output / "train" / "images",
            output / "train" / "labels",
            conf=CONFIG["auto_annotate_conf"]
        )
        stats["train"] += count
        print(f"  Auto-annotated: {count} images added to training")
    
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
    print("    MEGA DATASET CREATED")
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
    """Fine-tune existing model on mega dataset"""
    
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
    ds3_path = Path(CONFIG["ds3_images"])
    images = list(ds3_path.glob("*.png"))[:100]  # Test first 100
    
    detected = 0
    for img in tqdm(images, desc="Testing"):
        results = model(str(img), conf=0.5, verbose=False)
        if len(results[0].boxes) > 0:
            detected += 1
    
    detection_rate = detected / len(images) * 100
    
    print(f"\nDS3 Detection Rate: {detected}/{len(images)} = {detection_rate:.1f}%")
    print(f"(Previous was 34.6%)")
    
    if detection_rate > 34.6:
        print(f"✅ Improvement: +{detection_rate - 34.6:.1f}%")
    
    return detection_rate


# ============================================
# MAIN
# ============================================
def main():
    print("\n" + "="*60)
    print("    LICENSE PLATE FINE-TUNING PIPELINE")
    print("="*60)
    print("\nThis script will:")
    print("  1. Merge UNIFIED_DATASET + DS4 + Auto-annotated DS3")
    print("  2. Fine-tune your existing best.pt model")
    print("  3. Evaluate on DS3 Indian plates")
    
    # Check files exist
    print("\n" + "-"*60)
    print("Checking files...")
    print("-"*60)
    
    checks = [
        (CONFIG["base_model"], "Base model"),
        (CONFIG["unified_dataset"], "UNIFIED_DATASET"),
        (CONFIG["ds4_path"], "DS4 (Kaggle)"),
        (CONFIG["ds3_images"], "DS3 images"),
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
    
    # Step 1: Create mega dataset
    output_path, stats = create_mega_dataset()
    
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
    print(f"  1. Test: python plate_recognizer.py --image test.jpg --model runs/detect/{CONFIG['output_model_name']}/weights/best.pt")
    print(f"  2. Evaluate: python evaluate_ds3.py (update model path)")


if __name__ == "__main__":
    main()

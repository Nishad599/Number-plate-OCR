"""
YOLOv8 License Plate Detection Training Script
===============================================
Optimized for RTX 5060 (8GB VRAM) + 32GB RAM
FIXED: MemoryError on Windows with multiprocessing
Run: python train_yolo.py
"""

from ultralytics import YOLO
import torch
from pathlib import Path


def check_environment():
    """Check GPU and environment setup"""
    print("=" * 60)
    print("    ENVIRONMENT CHECK")
    print("=" * 60)
    
    # Check CUDA
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")
    
    if cuda_available:
        print(f"GPU Device: {torch.cuda.get_device_name(0)}")
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU Memory: {gpu_mem:.1f} GB")
    else:
        print("WARNING: No GPU detected! Training will be SLOW on CPU.")
        return False
    
    # Check dataset
    data_yaml = Path("UNIFIED_DATASET/data.yaml")
    if data_yaml.exists():
        print(f"Dataset Config: {data_yaml} [OK]")
    else:
        print(f"Dataset Config: {data_yaml} [NOT FOUND]")
        return False
    
    # Check folders
    train_images = Path("UNIFIED_DATASET/train/images")
    train_labels = Path("UNIFIED_DATASET/train/labels")
    
    if train_images.exists() and train_labels.exists():
        img_count = len(list(train_images.glob("*")))
        lbl_count = len(list(train_labels.glob("*")))
        print(f"Train Images: {img_count}")
        print(f"Train Labels: {lbl_count}")
        
        if img_count != lbl_count:
            print(f"WARNING: Mismatch! {abs(img_count - lbl_count)} files differ")
    else:
        print("ERROR: Training folders not found!")
        return False
    
    print("=" * 60)
    return True


def train():
    """Main training function"""
    
    # Load model (yolov8s = small, good balance for 8GB VRAM)
    model = YOLO("yolov8s.pt")
    
    print("\n" + "=" * 60)
    print("    STARTING YOLOV8 TRAINING")
    print("=" * 60)
    print("Model: yolov8s.pt")
    print("Epochs: 100")
    print("Batch Size: 16")
    print("Image Size: 640")
    print("Workers: 0 (Windows fix)")
    print("Cache: disk (memory fix)")
    print("=" * 60 + "\n")
    
    # Train with FIXED settings for Windows
    results = model.train(
        # Dataset
        data="UNIFIED_DATASET/data.yaml",
        
        # Training params
        epochs=100,
        batch=16,
        imgsz=640,
        
        # FIXED: Windows multiprocessing issues
        workers=0,              # CHANGED: 0 workers avoids Windows spawn issues
        cache="disk",           # CHANGED: disk cache instead of RAM
        device=0,               # Use GPU 0
        
        # Augmentation
        augment=True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        
        # Training settings
        optimizer="auto",
        lr0=0.01,
        lrf=0.01,
        patience=50,
        
        # Saving
        save=True,
        save_period=10,         # Save every 10 epochs
        project="runs/detect",
        name="license_plate_v1",
        exist_ok=True,
        
        # Other
        pretrained=True,
        verbose=True,
        amp=True,               # Mixed precision (faster on RTX)
    )
    
    # Post-training info
    print("\n" + "=" * 60)
    print("    TRAINING COMPLETE!")
    print("=" * 60)
    print("\nBest Model: runs/detect/license_plate_v1/weights/best.pt")
    print("\nNext steps:")
    print("  Validate: yolo detect val model=runs/detect/license_plate_v1/weights/best.pt data=UNIFIED_DATASET/data.yaml")
    print("  Predict:  yolo detect predict model=runs/detect/license_plate_v1/weights/best.pt source=test_image.jpg")
    
    return results


def main():
    if not check_environment():
        print("\nFix the issues above before training.")
        return
    
    print("\nReady to start training?")
    response = input("Press Enter to start or 'q' to quit: ")
    
    if response.lower() == 'q':
        print("Cancelled.")
        return
    
    train()


if __name__ == "__main__":
    main()

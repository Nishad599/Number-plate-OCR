#!/usr/bin/env python3
"""
Unified Dataset Preprocessing Pipeline for License Plate Detection
===================================================================
Merges DS1 (Pascal VOC) and DS2 (YOLO) into a unified YOLO dataset.

Usage:
    python prepare_unified_dataset.py

Output:
    UNIFIED_DATASET/ folder with train/valid/test splits
"""

import os
import shutil
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image
from PIL.ExifTags import TAGS
from collections import defaultdict
from tqdm import tqdm
import yaml

# ==============================================================================
# CONFIGURATION
# ==============================================================================

# Dataset paths
DS1_PATH = Path("Dataset/DS1")
DS2_PATH = Path("Dataset/DS2")
OUTPUT_PATH = Path("UNIFIED_DATASET")

# Split ratios
TRAIN_RATIO = 0.70
VALID_RATIO = 0.15
TEST_RATIO = 0.15

# Class mapping
# DS1 uses "licence", DS2 uses "License_Plate" -> unified as class 0
CLASS_NAME = "License_Plate"
CLASS_ID = 0

# Random seed for reproducibility
RANDOM_SEED = 42

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def fix_exif_orientation(image: Image.Image) -> Image.Image:
    """Fix image orientation based on EXIF data."""
    try:
        exif = image._getexif()
        if exif is None:
            return image
        
        orientation_key = None
        for key, val in TAGS.items():
            if val == 'Orientation':
                orientation_key = key
                break
        
        if orientation_key and orientation_key in exif:
            orientation = exif[orientation_key]
            
            if orientation == 2:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
            elif orientation == 3:
                image = image.rotate(180)
            elif orientation == 4:
                image = image.transpose(Image.FLIP_TOP_BOTTOM)
            elif orientation == 5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT).rotate(90, expand=True)
            elif orientation == 6:
                image = image.rotate(270, expand=True)
            elif orientation == 7:
                image = image.transpose(Image.FLIP_LEFT_RIGHT).rotate(270, expand=True)
            elif orientation == 8:
                image = image.rotate(90, expand=True)
    except (AttributeError, KeyError, TypeError):
        pass
    
    return image


def validate_and_process_image(image_path: Path, output_path: Path) -> tuple[bool, int, int]:
    """
    Validate image, fix EXIF orientation, and save to output path.
    Returns: (success, width, height)
    """
    try:
        with Image.open(image_path) as img:
            # Fix EXIF orientation
            img = fix_exif_orientation(img)
            
            # Convert to RGB if necessary (handle RGBA, grayscale, etc.)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            width, height = img.size
            
            # Save as JPEG for consistency
            output_path = output_path.with_suffix('.jpg')
            img.save(output_path, 'JPEG', quality=95)
            
            return True, width, height
    except Exception as e:
        print(f"  ⚠️  Failed to process {image_path}: {e}")
        return False, 0, 0


def pascal_voc_to_yolo(xml_path: Path, img_width: int, img_height: int) -> list[str]:
    """
    Convert Pascal VOC XML annotation to YOLO format.
    Returns list of YOLO annotation lines.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    yolo_lines = []
    
    for obj in root.findall('object'):
        class_name = obj.find('name').text.lower()
        
        # Map any license plate class names to class 0
        if 'licen' in class_name or 'plate' in class_name:
            class_id = CLASS_ID
        else:
            print(f"  ⚠️  Unknown class '{class_name}' in {xml_path}")
            continue
        
        bbox = obj.find('bndbox')
        xmin = float(bbox.find('xmin').text)
        ymin = float(bbox.find('ymin').text)
        xmax = float(bbox.find('xmax').text)
        ymax = float(bbox.find('ymax').text)
        
        # Convert to YOLO format (center_x, center_y, width, height) - normalized
        x_center = ((xmin + xmax) / 2) / img_width
        y_center = ((ymin + ymax) / 2) / img_height
        width = (xmax - xmin) / img_width
        height = (ymax - ymin) / img_height
        
        # Clamp values to [0, 1]
        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        width = max(0, min(1, width))
        height = max(0, min(1, height))
        
        yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    
    return yolo_lines


def copy_yolo_label(src_label: Path, dst_label: Path) -> int:
    """
    Copy YOLO label file, normalizing class IDs to 0.
    Returns number of annotations.
    """
    if not src_label.exists():
        return 0
    
    with open(src_label, 'r') as f:
        lines = f.readlines()
    
    normalized_lines = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 5:
            # Replace class ID with 0 (all are license plates)
            parts[0] = '0'
            normalized_lines.append(' '.join(parts))
    
    with open(dst_label, 'w') as f:
        f.write('\n'.join(normalized_lines))
    
    return len(normalized_lines)


# ==============================================================================
# MAIN PROCESSING FUNCTIONS
# ==============================================================================

def process_ds1(temp_dir: Path, stats: dict) -> list[tuple[Path, Path]]:
    """Process DS1 (Pascal VOC format) and return list of (image, label) pairs."""
    print("\n📦 Processing DS1 (Pascal VOC format)...")
    
    images_dir = DS1_PATH / "images"
    annotations_dir = DS1_PATH / "annotations"
    
    ds1_output = temp_dir / "ds1"
    ds1_images = ds1_output / "images"
    ds1_labels = ds1_output / "labels"
    ds1_images.mkdir(parents=True, exist_ok=True)
    ds1_labels.mkdir(parents=True, exist_ok=True)
    
    pairs = []
    
    # Get all image files
    image_files = list(images_dir.glob("*.png")) + list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.jpeg"))
    
    for img_path in tqdm(image_files, desc="  Converting DS1"):
        # Find corresponding XML
        xml_path = annotations_dir / f"{img_path.stem}.xml"
        if not xml_path.exists():
            stats['ds1_missing_annotation'] += 1
            continue
        
        # Process image
        output_img_path = ds1_images / f"ds1_{img_path.stem}.jpg"
        success, width, height = validate_and_process_image(img_path, output_img_path)
        
        if not success:
            stats['ds1_corrupted'] += 1
            continue
        
        # Convert annotation
        yolo_lines = pascal_voc_to_yolo(xml_path, width, height)
        
        if not yolo_lines:
            stats['ds1_no_annotations'] += 1
            continue
        
        # Write YOLO label
        output_label_path = ds1_labels / f"ds1_{img_path.stem}.txt"
        with open(output_label_path, 'w') as f:
            f.write('\n'.join(yolo_lines))
        
        pairs.append((output_img_path, output_label_path))
        stats['ds1_processed'] += 1
        stats['ds1_annotations'] += len(yolo_lines)
    
    print(f"  ✅ DS1: {stats['ds1_processed']} images processed, {stats['ds1_annotations']} annotations")
    return pairs


def process_ds2(temp_dir: Path, stats: dict) -> list[tuple[Path, Path]]:
    """Process DS2 (YOLO format) and return list of (image, label) pairs."""
    print("\n📦 Processing DS2 (YOLO format)...")
    
    ds2_output = temp_dir / "ds2"
    ds2_images = ds2_output / "images"
    ds2_labels = ds2_output / "labels"
    ds2_images.mkdir(parents=True, exist_ok=True)
    ds2_labels.mkdir(parents=True, exist_ok=True)
    
    pairs = []
    
    # Process all splits from DS2
    for split in ['train', 'valid', 'test']:
        split_images = DS2_PATH / split / "images"
        split_labels = DS2_PATH / split / "labels"
        
        if not split_images.exists():
            continue
        
        image_files = list(split_images.glob("*.jpg")) + list(split_images.glob("*.png")) + list(split_images.glob("*.jpeg"))
        
        for img_path in tqdm(image_files, desc=f"  Processing DS2/{split}"):
            # Find corresponding label
            label_path = split_labels / f"{img_path.stem}.txt"
            
            # Process image
            output_img_path = ds2_images / f"ds2_{split}_{img_path.name}"
            output_img_path = output_img_path.with_suffix('.jpg')
            
            success, width, height = validate_and_process_image(img_path, output_img_path)
            
            if not success:
                stats['ds2_corrupted'] += 1
                continue
            
            # Copy and normalize label
            output_label_path = ds2_labels / f"ds2_{split}_{img_path.stem}.txt"
            num_annotations = copy_yolo_label(label_path, output_label_path)
            
            if num_annotations == 0:
                stats['ds2_no_annotations'] += 1
                # Still include images without annotations (negative examples)
                # Uncomment next line to skip them
                # continue
            
            pairs.append((output_img_path, output_label_path))
            stats['ds2_processed'] += 1
            stats['ds2_annotations'] += num_annotations
    
    print(f"  ✅ DS2: {stats['ds2_processed']} images processed, {stats['ds2_annotations']} annotations")
    return pairs


def create_splits(pairs: list[tuple[Path, Path]], stats: dict) -> dict:
    """Create train/valid/test splits."""
    print("\n📊 Creating 70/15/15 splits...")
    
    random.seed(RANDOM_SEED)
    random.shuffle(pairs)
    
    total = len(pairs)
    train_end = int(total * TRAIN_RATIO)
    valid_end = train_end + int(total * VALID_RATIO)
    
    splits = {
        'train': pairs[:train_end],
        'valid': pairs[train_end:valid_end],
        'test': pairs[valid_end:]
    }
    
    stats['train_count'] = len(splits['train'])
    stats['valid_count'] = len(splits['valid'])
    stats['test_count'] = len(splits['test'])
    
    print(f"  📁 Train: {stats['train_count']} images")
    print(f"  📁 Valid: {stats['valid_count']} images")
    print(f"  📁 Test:  {stats['test_count']} images")
    
    return splits


def copy_to_final_structure(splits: dict) -> None:
    """Copy files to final UNIFIED_DATASET structure."""
    print("\n📂 Creating final dataset structure...")
    
    # Create output directories
    for split_name in ['train', 'valid', 'test']:
        (OUTPUT_PATH / split_name / 'images').mkdir(parents=True, exist_ok=True)
        (OUTPUT_PATH / split_name / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Copy files
    for split_name, pairs in splits.items():
        print(f"  Copying {split_name}...")
        for img_path, label_path in tqdm(pairs, desc=f"    {split_name}"):
            # Copy image
            dst_img = OUTPUT_PATH / split_name / 'images' / img_path.name
            shutil.copy2(img_path, dst_img)
            
            # Copy label (if exists and has content)
            if label_path.exists() and label_path.stat().st_size > 0:
                dst_label = OUTPUT_PATH / split_name / 'labels' / label_path.name
                shutil.copy2(label_path, dst_label)


def create_data_yaml() -> None:
    """Create YOLOv8 data.yaml configuration file."""
    print("\n📝 Creating data.yaml...")
    
    data = {
        'path': str(OUTPUT_PATH.absolute()),
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': 1,
        'names': [CLASS_NAME]
    }
    
    yaml_path = OUTPUT_PATH / 'data.yaml'
    with open(yaml_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    
    print(f"  ✅ Created {yaml_path}")


def create_report(stats: dict) -> None:
    """Create dataset statistics report."""
    print("\n📊 Creating dataset report...")
    
    report = f"""
================================================================================
                    UNIFIED DATASET REPORT
================================================================================

📁 SOURCE DATASETS
------------------
DS1 (Pascal VOC):
  • Total images processed: {stats['ds1_processed']}
  • Total annotations: {stats['ds1_annotations']}
  • Corrupted/skipped: {stats['ds1_corrupted']}
  • Missing annotations: {stats['ds1_missing_annotation']}

DS2 (YOLO):
  • Total images processed: {stats['ds2_processed']}
  • Total annotations: {stats['ds2_annotations']}
  • Corrupted/skipped: {stats['ds2_corrupted']}

📊 FINAL DATASET
----------------
Total Images: {stats['train_count'] + stats['valid_count'] + stats['test_count']}

Split Distribution:
  • Train: {stats['train_count']} images ({stats['train_count']/(stats['train_count'] + stats['valid_count'] + stats['test_count'])*100:.1f}%)
  • Valid: {stats['valid_count']} images ({stats['valid_count']/(stats['train_count'] + stats['valid_count'] + stats['test_count'])*100:.1f}%)
  • Test:  {stats['test_count']} images ({stats['test_count']/(stats['train_count'] + stats['valid_count'] + stats['test_count'])*100:.1f}%)

📋 CLASS MAPPING
----------------
All classes normalized to:
  • Class 0: {CLASS_NAME}

Original classes mapped:
  • DS1: "licence" → 0
  • DS2: "License_Plate" → 0

📁 OUTPUT STRUCTURE
-------------------
UNIFIED_DATASET/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
├── data.yaml
└── dataset_report.txt

================================================================================
                    Ready for YOLOv8 Training!
================================================================================

To train YOLOv8:
    from ultralytics import YOLO
    model = YOLO('yolov8n.pt')
    model.train(data='UNIFIED_DATASET/data.yaml', epochs=100, imgsz=640)

================================================================================
"""
    
    report_path = OUTPUT_PATH / 'dataset_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"  ✅ Created {report_path}")
    print(report)


# ==============================================================================
# MAIN ENTRY POINT
# ==============================================================================

def main():
    print("=" * 70)
    print("    UNIFIED DATASET PREPROCESSING PIPELINE")
    print("    License Plate Detection - DS1 + DS2 Merge")
    print("=" * 70)
    
    # Initialize statistics
    stats = defaultdict(int)
    
    # Check source datasets exist
    if not DS1_PATH.exists():
        print(f"❌ DS1 not found at {DS1_PATH}")
        return
    if not DS2_PATH.exists():
        print(f"❌ DS2 not found at {DS2_PATH}")
        return
    
    # Create temp directory for processing
    temp_dir = Path("_temp_processing")
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir()
    
    # Clean output directory
    if OUTPUT_PATH.exists():
        print(f"\n⚠️  Removing existing {OUTPUT_PATH}...")
        shutil.rmtree(OUTPUT_PATH)
    
    try:
        # Process datasets
        ds1_pairs = process_ds1(temp_dir, stats)
        ds2_pairs = process_ds2(temp_dir, stats)
        
        # Combine all pairs
        all_pairs = ds1_pairs + ds2_pairs
        print(f"\n📊 Total images to merge: {len(all_pairs)}")
        
        # Create splits
        splits = create_splits(all_pairs, stats)
        
        # Copy to final structure
        copy_to_final_structure(splits)
        
        # Create data.yaml
        create_data_yaml()
        
        # Create report
        create_report(stats)
        
        print("\n" + "=" * 70)
        print("    ✅ DATASET PREPARATION COMPLETE!")
        print("=" * 70)
        print(f"\n📁 Output: {OUTPUT_PATH.absolute()}")
        print(f"📊 Total images: {len(all_pairs)}")
        print("\n🚀 Ready for training with YOLOv8!")
        
    finally:
        # Clean up temp directory
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
            print("\n🧹 Cleaned up temporary files")


if __name__ == "__main__":
    main()

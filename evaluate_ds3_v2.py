"""
DS3 Evaluation Script WITH Post-Processing
===========================================
Tests improvement from OCR error correction
Run: python evaluate_ds3_v2.py
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from ultralytics import YOLO
import easyocr
import re
import time
from tqdm import tqdm
from datetime import datetime


# ============================================
# CONFIGURATION
# ============================================
CONFIG = {
    "model_path": "runs/detect/license_plate_v3_roboflow/weights/best.pt",
    "ds3_images": "Dataset/DS3/images",
    "ds3_excel": "Dataset/DS3/number_plate.xlsx",
    "confidence": 0.5,
    "output_dir": "ds3_results",
}


# ============================================
# OCR POST-PROCESSING
# ============================================
def correct_indian_plate(text):
    """
    Correct common OCR errors for Indian license plates
    Format: SS NN XX NNNN (e.g., MH12AB1234)
    """
    if not text:
        return ""
    
    # Clean and uppercase
    text = text.upper().strip()
    text = re.sub(r'[^A-Z0-9]', '', text)
    
    if len(text) < 4:
        return text
    
    chars = list(text)
    
    # Positions 0-1: State code (must be letters)
    for i in range(min(2, len(chars))):
        if chars[i] == '0':
            chars[i] = 'O'
        elif chars[i] == '1':
            chars[i] = 'I'
        elif chars[i] == '8':
            chars[i] = 'B'
        elif chars[i] == '5':
            chars[i] = 'S'
        elif chars[i] == '4':
            chars[i] = 'A'
    
    # Positions 2-3: District code (must be digits)
    for i in range(2, min(4, len(chars))):
        if chars[i] == 'O':
            chars[i] = '0'
        elif chars[i] in ['I', 'L']:
            chars[i] = '1'
        elif chars[i] == 'S':
            chars[i] = '5'
        elif chars[i] == 'B':
            chars[i] = '8'
        elif chars[i] == 'Z':
            chars[i] = '2'
        elif chars[i] == 'G':
            chars[i] = '6'
        elif chars[i] == 'A':
            chars[i] = '4'
    
    # Find series start (after district digits)
    series_start = 2
    for i in range(2, min(4, len(chars))):
        if chars[i].isdigit():
            series_start = i + 1
    
    # Series positions: convert digits to letters
    series_end = series_start
    for i in range(series_start, min(series_start + 3, len(chars))):
        if chars[i].isdigit():
            mapping = {'0': 'O', '1': 'I', '8': 'B', '5': 'S', '6': 'G', '2': 'Z', '4': 'A'}
            if chars[i] in mapping:
                chars[i] = mapping[chars[i]]
        if chars[i].isalpha():
            series_end = i + 1
        else:
            break
    
    # Remaining: convert letters to digits
    for i in range(series_end, len(chars)):
        if chars[i].isalpha():
            mapping = {'O': '0', 'I': '1', 'L': '1', 'B': '8', 'S': '5', 'G': '6', 'Z': '2', 'A': '4'}
            if chars[i] in mapping:
                chars[i] = mapping[chars[i]]
    
    return ''.join(chars)


# ============================================
# EASYOCR ENGINE
# ============================================
class PlateOCR:
    def __init__(self, use_gpu=True):
        print("Loading EasyOCR...")
        self.reader = easyocr.Reader(['en'], gpu=use_gpu)
        print("EasyOCR ready!")
    
    def read(self, image):
        try:
            results = self.reader.readtext(image)
            if results:
                texts = [r[1] for r in results]
                confidences = [r[2] for r in results]
                return " ".join(texts), float(np.mean(confidences))
        except:
            pass
        return "", 0.0


# ============================================
# PREPROCESSING
# ============================================
def preprocess_plate(image):
    h, w = image.shape[:2]
    if w < 200:
        scale = 200 / w
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    denoised = cv2.bilateralFilter(gray, 11, 17, 17)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    
    return enhanced


# ============================================
# TEXT UTILITIES
# ============================================
def clean_text(text):
    if not text:
        return ""
    text = text.upper()
    text = re.sub(r'[^A-Z0-9]', '', text)
    return text


def calculate_similarity(pred, truth):
    pred = clean_text(pred)
    truth = clean_text(truth)
    
    if not truth:
        return 0.0
    if pred == truth:
        return 1.0
    
    matches = 0
    max_len = max(len(pred), len(truth))
    min_len = min(len(pred), len(truth))
    
    for i in range(min_len):
        if pred[i] == truth[i]:
            matches += 1
    
    return matches / max_len if max_len > 0 else 0.0


def levenshtein_distance(s1, s2):
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    
    prev_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = prev_row[j + 1] + 1
            deletions = curr_row[j] + 1
            substitutions = prev_row[j] + (c1 != c2)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row
    
    return prev_row[-1]


# ============================================
# MAIN EVALUATOR
# ============================================
class DS3Evaluator:
    def __init__(self):
        print(f"Loading YOLO model: {CONFIG['model_path']}")
        self.yolo = YOLO(CONFIG["model_path"])
        print("YOLO loaded!")
        
        self.ocr = PlateOCR(use_gpu=True)
        
        print(f"Loading ground truth: {CONFIG['ds3_excel']}")
        self.ground_truth = pd.read_excel(CONFIG["ds3_excel"])
        print(f"Ground truth loaded: {len(self.ground_truth)} entries")
        
        self.output_dir = Path(CONFIG["output_dir"])
        self.output_dir.mkdir(exist_ok=True)
        
        self.results = []
    
    def detect_and_read(self, image_path):
        image = cv2.imread(str(image_path))
        if image is None:
            return None, None, 0.0, 0.0
        
        results = self.yolo(image, conf=CONFIG["confidence"], verbose=False)
        
        if len(results[0].boxes) == 0:
            return None, None, 0.0, 0.0
        
        boxes = results[0].boxes
        best_idx = boxes.conf.argmax()
        box = boxes[best_idx]
        
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        det_conf = float(box.conf[0])
        
        plate = image[y1:y2, x1:x2]
        processed = preprocess_plate(plate)
        
        raw_text, ocr_conf = self.ocr.read(processed)
        raw_text = clean_text(raw_text)
        corrected_text = correct_indian_plate(raw_text)
        
        return raw_text, corrected_text, det_conf, ocr_conf
    
    def evaluate(self, max_images=None):
        images_dir = Path(CONFIG["ds3_images"])
        
        print("\n" + "="*60)
        print("    DS3 EVALUATION (WITH POST-PROCESSING)")
        print("="*60)
        
        total = len(self.ground_truth)
        if max_images:
            total = min(total, max_images)
        
        # Stats for raw OCR
        raw_detected = 0
        raw_exact = 0
        raw_similarity = 0
        
        # Stats for corrected OCR
        corr_exact = 0
        corr_similarity = 0
        
        for idx in tqdm(range(total), desc="Evaluating"):
            row = self.ground_truth.iloc[idx]
            image_name = row['Image']
            ground_truth = str(row['GroundTruthNumber']).strip()
            
            image_path = images_dir / image_name
            if not image_path.exists():
                for ext in ['.png', '.jpg', '.jpeg']:
                    test_path = images_dir / f"{Path(image_name).stem}{ext}"
                    if test_path.exists():
                        image_path = test_path
                        break
            
            if not image_path.exists():
                self.results.append({
                    "image": image_name,
                    "ground_truth": ground_truth,
                    "raw_pred": "",
                    "corrected_pred": "",
                    "detected": False,
                    "raw_exact": False,
                    "corrected_exact": False,
                    "raw_similarity": 0.0,
                    "corrected_similarity": 0.0,
                })
                continue
            
            raw_text, corrected_text, det_conf, ocr_conf = self.detect_and_read(image_path)
            
            is_detected = raw_text is not None
            raw_text = raw_text or ""
            corrected_text = corrected_text or ""
            gt_clean = clean_text(ground_truth)
            
            raw_is_exact = raw_text == gt_clean
            corr_is_exact = corrected_text == gt_clean
            raw_sim = calculate_similarity(raw_text, gt_clean)
            corr_sim = calculate_similarity(corrected_text, gt_clean)
            
            if is_detected:
                raw_detected += 1
            if raw_is_exact:
                raw_exact += 1
            if corr_is_exact:
                corr_exact += 1
            raw_similarity += raw_sim
            corr_similarity += corr_sim
            
            self.results.append({
                "image": image_name,
                "ground_truth": gt_clean,
                "raw_pred": raw_text,
                "corrected_pred": corrected_text,
                "detected": is_detected,
                "raw_exact": raw_is_exact,
                "corrected_exact": corr_is_exact,
                "raw_similarity": raw_sim,
                "corrected_similarity": corr_sim,
                "det_conf": det_conf,
                "ocr_conf": ocr_conf,
            })
        
        metrics = {
            "total_images": total,
            "detected": raw_detected,
            "detection_rate": raw_detected / total * 100,
            "raw_exact": raw_exact,
            "raw_exact_rate": raw_exact / total * 100,
            "corrected_exact": corr_exact,
            "corrected_exact_rate": corr_exact / total * 100,
            "raw_similarity": raw_similarity / total * 100,
            "corrected_similarity": corr_similarity / total * 100,
            "improvement": (corr_exact - raw_exact),
            "improvement_pct": (corr_exact - raw_exact) / total * 100,
        }
        
        return metrics
    
    def save_results(self, metrics):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        df = pd.DataFrame(self.results)
        csv_path = self.output_dir / f"ds3_v2_results_{timestamp}.csv"
        df.to_csv(csv_path, index=False)
        print(f"\nDetailed results saved: {csv_path}")
        
        report = f"""
{'='*60}
    DS3 EVALUATION REPORT (WITH POST-PROCESSING)
    {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
{'='*60}

DETECTION RESULTS
-----------------
Plates Detected: {metrics['detected']} / {metrics['total_images']}
Detection Rate: {metrics['detection_rate']:.1f}%

OCR COMPARISON
--------------
                        Raw OCR    Post-Processed
Exact Matches:          {metrics['raw_exact']:>5}          {metrics['corrected_exact']:>5}
Exact Match Rate:       {metrics['raw_exact_rate']:>5.1f}%         {metrics['corrected_exact_rate']:>5.1f}%
Avg Similarity:         {metrics['raw_similarity']:>5.1f}%         {metrics['corrected_similarity']:>5.1f}%

IMPROVEMENT FROM POST-PROCESSING
--------------------------------
Additional Exact Matches: +{metrics['improvement']}
Improvement: +{metrics['improvement_pct']:.1f}%

{'='*60}

SAMPLE CORRECTIONS
{'='*60}
"""
        # Show corrections that worked
        corrections = [r for r in self.results if r['corrected_exact'] and not r['raw_exact']]
        report += f"\nSuccessful Corrections: {len(corrections)}\n"
        for r in corrections[:15]:
            report += f"  {r['ground_truth']}: {r['raw_pred']} -> {r['corrected_pred']} [FIXED]\n"
        
        report_path = self.output_dir / f"ds3_v2_report_{timestamp}.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"Report saved: {report_path}")
        
        return report


def main():
    print("\n" + "="*60)
    print("    DS3 EVALUATION WITH POST-PROCESSING")
    print("="*60 + "\n")
    
    evaluator = DS3Evaluator()
    
    print("\nStarting evaluation...")
    start_time = time.time()
    
    metrics = evaluator.evaluate()
    
    elapsed = time.time() - start_time
    
    print("\n" + "="*60)
    print("    RESULTS COMPARISON")
    print("="*60)
    print(f"\nTotal Images: {metrics['total_images']}")
    print(f"Detection Rate: {metrics['detection_rate']:.1f}%")
    print(f"\n{'Metric':<25} {'Raw OCR':>12} {'Post-Processed':>15}")
    print("-" * 55)
    print(f"{'Exact Matches':<25} {metrics['raw_exact']:>12} {metrics['corrected_exact']:>15}")
    print(f"{'Exact Match Rate':<25} {metrics['raw_exact_rate']:>11.1f}% {metrics['corrected_exact_rate']:>14.1f}%")
    print(f"{'Avg Similarity':<25} {metrics['raw_similarity']:>11.1f}% {metrics['corrected_similarity']:>14.1f}%")
    print(f"\nImprovement: +{metrics['improvement']} exact matches (+{metrics['improvement_pct']:.1f}%)")
    
    report = evaluator.save_results(metrics)
    print(report)


if __name__ == "__main__":
    main()

"""
License Plate Recognition with Indian Guardrails
=================================================
YOLO Detection + EasyOCR + Indian Plate Validation
Filters false positives using RTO format rules

Run: python plate_recognizer_v2.py --image path/to/image.jpg
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import argparse
import re
import time
import os
from PIL import Image


# ============================================
# CONFIGURATION
# ============================================
CONFIG = {
    "model_path": "runs/detect/license_plate_v2_indian/weights/best.pt",
    "confidence": 0.5,
    "save_crops": True,
    "output_dir": "results",
    "validate_indian": True,  # Enable guardrails
}


# ============================================
# INDIAN PLATE VALIDATOR (Embedded)
# ============================================
INDIAN_STATE_CODES = {
    'AN': 'Andaman & Nicobar', 'AP': 'Andhra Pradesh', 'AR': 'Arunachal Pradesh',
    'AS': 'Assam', 'BR': 'Bihar', 'CG': 'Chhattisgarh', 'CH': 'Chandigarh',
    'DD': 'Daman & Diu', 'DL': 'Delhi', 'DN': 'Dadra & Nagar Haveli',
    'GA': 'Goa', 'GJ': 'Gujarat', 'HP': 'Himachal Pradesh', 'HR': 'Haryana',
    'JH': 'Jharkhand', 'JK': 'Jammu & Kashmir', 'KA': 'Karnataka', 'KL': 'Kerala',
    'LA': 'Ladakh', 'LD': 'Lakshadweep', 'MH': 'Maharashtra', 'ML': 'Meghalaya',
    'MN': 'Manipur', 'MP': 'Madhya Pradesh', 'MZ': 'Mizoram', 'NL': 'Nagaland',
    'OD': 'Odisha', 'OR': 'Odisha', 'PB': 'Punjab', 'PY': 'Puducherry',
    'RJ': 'Rajasthan', 'SK': 'Sikkim', 'TN': 'Tamil Nadu', 'TR': 'Tripura',
    'TS': 'Telangana', 'UK': 'Uttarakhand', 'UP': 'Uttar Pradesh', 'WB': 'West Bengal',
}

PLATE_PATTERNS = {
    "standard": r'^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{1,4}$',
    "old_format": r'^[A-Z]{2}\d{1,2}\d{4}$',
    "bharat_series": r'^\d{2}BH\d{4}[A-Z]{2}$',
    "diplomatic": r'^\d{2,3}(CD|CC|UN)\d{1,4}$',
    "military": r'^\d{2,3}[A-Z]\d{5,6}[A-Z]?$',
}

DIGIT_TO_LETTER = {'0': 'O', '1': 'I', '2': 'Z', '4': 'A', '5': 'S', '6': 'G', '8': 'B'}
LETTER_TO_DIGIT = {'O': '0', 'I': '1', 'L': '1', 'Z': '2', 'A': '4', 'S': '5', 'G': '6', 'B': '8', 'D': '0', 'T': '7'}

REJECT_WORDS = [
    'TYPE', 'TYPES', 'PLATE', 'PLATES', 'NUMBER', 'INDIA', 'INDIAN',
    'CAR', 'CARS', 'VEHICLE', 'VEHICLES', 'PRIVATE', 'COMMERCIAL',
    'ELECTRIC', 'MILITARY', 'EMBASSY', 'RENTAL', 'TRANSPORT',
    'REGISTRATION', 'CERTIFICATE', 'TEMPORARY', 'DIPLOMAT',
    'GOVERNOR', 'PRESIDENT', 'CONSULATE', 'TRADE', 'SELF',
    'WHITE', 'YELLOW', 'GREEN', 'RED', 'BLUE', 'BLACK',
    'THE', 'AND', 'FOR', 'WITH', 'ONLY', 'NEW', 'OLD', 'RTO'
]


class IndianPlateValidator:
    """Validates OCR text against Indian plate formats"""
    
    @staticmethod
    def clean(text):
        if not text:
            return ""
        return re.sub(r'[^A-Z0-9]', '', text.upper().strip())
    
    @staticmethod
    def should_reject(text):
        clean = IndianPlateValidator.clean(text)
        
        if len(clean) < 6:
            return True, f"Too short ({len(clean)} chars)"
        if len(clean) > 13:
            return True, f"Too long ({len(clean)} chars)"
        
        letters = sum(1 for c in clean if c.isalpha())
        digits = sum(1 for c in clean if c.isdigit())
        
        if letters > 6:
            return True, f"Too many letters ({letters})"
        if digits < 2:
            return True, f"Too few digits ({digits})"
        if letters == len(clean) or digits == len(clean):
            return True, "All same type"
        
        for word in REJECT_WORDS:
            if word in clean:
                return True, f"Contains '{word}'"
        
        return False, ""
    
    @staticmethod
    def correct_ocr(text):
        clean = IndianPlateValidator.clean(text)
        if len(clean) < 6:
            return clean
        
        chars = list(clean)
        
        # State code (positions 0-1): LETTERS
        for i in range(min(2, len(chars))):
            if chars[i] in DIGIT_TO_LETTER:
                chars[i] = DIGIT_TO_LETTER[chars[i]]
        
        # District (positions 2-3): DIGITS
        district_end = 2
        for i in range(2, min(4, len(chars))):
            if chars[i] in LETTER_TO_DIGIT:
                chars[i] = LETTER_TO_DIGIT[chars[i]]
            if chars[i].isdigit():
                district_end = i + 1
            else:
                break
        
        # Series: LETTERS
        series_end = district_end
        for i in range(district_end, min(district_end + 3, len(chars))):
            if chars[i] in DIGIT_TO_LETTER:
                chars[i] = DIGIT_TO_LETTER[chars[i]]
            if chars[i].isalpha():
                series_end = i + 1
            else:
                break
        
        # Number: DIGITS
        for i in range(series_end, len(chars)):
            if chars[i] in LETTER_TO_DIGIT:
                chars[i] = LETTER_TO_DIGIT[chars[i]]
        
        return ''.join(chars)
    
    @staticmethod
    def get_state(text):
        clean = IndianPlateValidator.clean(text)
        if len(clean) < 2:
            return None, None
        
        code = clean[:2]
        if code in INDIAN_STATE_CODES:
            return code, INDIAN_STATE_CODES[code]
        
        # Try OCR correction
        corrected = ''.join(DIGIT_TO_LETTER.get(c, c) for c in code)
        if corrected in INDIAN_STATE_CODES:
            return corrected, INDIAN_STATE_CODES[corrected]
        
        return None, None
    
    @staticmethod
    def match_pattern(text):
        clean = IndianPlateValidator.clean(text)
        for name, pattern in PLATE_PATTERNS.items():
            if re.match(pattern, clean):
                return True, name
        return False, ""
    
    @staticmethod
    def format_plate(text):
        clean = IndianPlateValidator.clean(text)
        if len(clean) < 6:
            return clean
        
        # BH Series
        if 'BH' in clean:
            m = re.match(r'^(\d{2})(BH)(\d{4})([A-Z]{2})$', clean)
            if m:
                return f"{m.group(1)} {m.group(2)} {m.group(3)} {m.group(4)}"
        
        # Diplomatic
        for code in ['CD', 'CC', 'UN']:
            if code in clean:
                m = re.match(rf'^(\d{{2,3}})({code})(\d{{1,4}})$', clean)
                if m:
                    return f"{m.group(1)} {m.group(2)} {m.group(3)}"
        
        # Standard
        state = clean[:2]
        rest = clean[2:]
        
        district = ""
        i = 0
        while i < len(rest) and i < 2 and rest[i].isdigit():
            district += rest[i]
            i += 1
        rest = rest[i:]
        
        series = ""
        i = 0
        while i < len(rest) and i < 3 and rest[i].isalpha():
            series += rest[i]
            i += 1
        
        parts = [p for p in [state, district, series, rest[i:]] if p]
        return ' '.join(parts)
    
    @staticmethod
    def validate(text):
        result = {
            "is_valid": False,
            "original": text,
            "corrected": "",
            "formatted": "",
            "state_code": None,
            "state_name": None,
            "plate_type": None,
            "rejection_reason": None
        }
        
        if not text:
            result["rejection_reason"] = "Empty"
            return result
        
        reject, reason = IndianPlateValidator.should_reject(text)
        if reject:
            result["rejection_reason"] = reason
            return result
        
        corrected = IndianPlateValidator.correct_ocr(text)
        result["corrected"] = corrected
        
        # Check for special formats
        is_special = any(x in corrected for x in ['CD', 'CC', 'UN', 'BH']) or \
                     bool(re.match(r'^\d{2,3}[A-Z]\d{5,6}[A-Z]?$', corrected))
        
        if not is_special:
            state_code, state_name = IndianPlateValidator.get_state(corrected)
            if not state_code:
                result["rejection_reason"] = f"Invalid state: {corrected[:2]}"
                return result
            result["state_code"] = state_code
            result["state_name"] = state_name
        
        matches, plate_type = IndianPlateValidator.match_pattern(corrected)
        if matches:
            result["is_valid"] = True
            result["plate_type"] = plate_type
            result["formatted"] = IndianPlateValidator.format_plate(corrected)
        else:
            result["rejection_reason"] = "Invalid format"
        
        return result


# ============================================
# OCR ENGINES
# ============================================
class EasyOCREngine:
    """EasyOCR-based text recognition"""
    def __init__(self, use_gpu=True):
        import easyocr
        print("Loading EasyOCR...")
        self.reader = easyocr.Reader(['en'], gpu=use_gpu, verbose=False)
        print("EasyOCR ready!")
    
    def read(self, image):
        try:
            results = self.reader.readtext(image)
            if results:
                texts = [r[1] for r in results]
                confs = [r[2] for r in results]
                return " ".join(texts), float(np.mean(confs))
        except Exception as e:
            print(f"EasyOCR Error: {e}")
        return "", 0.0


class TrOCREngine:
    """TrOCR (Transformer-based) text recognition"""
    def __init__(self, use_gpu=True, model_name="microsoft/trocr-base-printed"):
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        import torch
        
        print(f"Loading TrOCR: {model_name}...")
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name)
        
        self.device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()
        print(f"TrOCR ready on {self.device}!")
    
    def read(self, image):
        import torch
        try:
            # Convert to PIL Image
            if isinstance(image, np.ndarray):
                # Handle grayscale
                if len(image.shape) == 2:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                elif image.shape[2] == 3:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(image)
            else:
                pil_image = image
            
            # Process image
            pixel_values = self.processor(images=pil_image, return_tensors="pt").pixel_values
            pixel_values = pixel_values.to(self.device)
            
            # Generate text
            with torch.no_grad():
                generated_ids = self.model.generate(
                    pixel_values,
                    max_length=32,
                    num_beams=4,
                    early_stopping=True
                )
            
            text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            # TrOCR doesn't provide confidence directly, estimate from generation
            confidence = 0.85 if text else 0.0
            
            return text.strip(), confidence
        except Exception as e:
            print(f"TrOCR Error: {e}")
        return "", 0.0


# Alias for backward compatibility
PlateOCR = EasyOCREngine


# ============================================
# PREPROCESSING
# ============================================
def preprocess_plate(image):
    processed = {"original": image.copy()}
    
    h, w = image.shape[:2]
    if w < 200:
        scale = 200 / w
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    processed["resized"] = image.copy()
    
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    denoised = cv2.bilateralFilter(gray, 11, 17, 17)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    processed["enhanced"] = enhanced
    
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)
    processed["sharpened"] = sharpened
    
    return processed


# ============================================
# MAIN RECOGNIZER
# ============================================
class LicensePlateRecognizer:
    def __init__(self, model_path=None, use_gpu=True, validate_indian=True, ocr_engine="easyocr"):
        model_path = model_path or CONFIG["model_path"]
        print(f"Loading YOLO: {model_path}")
        self.yolo = YOLO(model_path)
        print("YOLO ready!")
        
        # Select OCR engine
        if ocr_engine.lower() == "trocr":
            self.ocr = TrOCREngine(use_gpu=use_gpu)
        else:
            self.ocr = EasyOCREngine(use_gpu=use_gpu)
        
        self.validate_indian = validate_indian
        self.output_dir = Path(CONFIG["output_dir"])
        self.output_dir.mkdir(exist_ok=True)
        
        print(f"Indian validation: {'ENABLED ✅' if validate_indian else 'DISABLED'}")
    
    def detect(self, image):
        results = self.yolo(image, conf=CONFIG["confidence"], verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                detections.append({"bbox": (x1, y1, x2, y2), "conf": conf})
        return detections
    
    def crop(self, image, bbox, pad=5):
        x1, y1, x2, y2 = bbox
        h, w = image.shape[:2]
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
        return image[y1:y2, x1:x2]
    
    def read_plate(self, plate_img):
        processed = preprocess_plate(plate_img)
        best_text, best_conf = "", 0.0
        
        for version in ["resized", "enhanced", "sharpened"]:
            if version in processed:
                text, conf = self.ocr.read(processed[version])
                if conf > best_conf and text:
                    best_text, best_conf = text, conf
        
        return best_text.upper().strip(), best_conf
    
    def process_image(self, image_path, save=True):
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
            name = Path(image_path).stem
        else:
            image = image_path
            name = "frame"
        
        if image is None:
            print("Error: Could not load image")
            return [], None
        
        start = time.time()
        detections = self.detect(image)
        
        results = []
        annotated = image.copy()
        valid_count = 0
        rejected_count = 0
        
        for i, det in enumerate(detections):
            bbox = det["bbox"]
            det_conf = det["conf"]
            
            plate_img = self.crop(image, bbox)
            raw_text, ocr_conf = self.read_plate(plate_img)
            
            if self.validate_indian:
                validation = IndianPlateValidator.validate(raw_text)
                
                if validation["is_valid"]:
                    plate_text = validation["formatted"]
                    state_name = validation["state_name"]
                    plate_type = validation["plate_type"]
                    valid_count += 1
                else:
                    rejected_count += 1
                    continue  # Skip invalid
            else:
                plate_text = raw_text
                state_name = None
                plate_type = None
            
            results.append({
                "plate": plate_text,
                "det_conf": det_conf,
                "ocr_conf": ocr_conf,
                "bbox": bbox,
                "state": state_name,
                "type": plate_type,
            })
            
            # Draw
            x1, y1, x2, y2 = bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated, f"{plate_text} ({det_conf:.0%})", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            if CONFIG["save_crops"]:
                cv2.imwrite(str(self.output_dir / f"{name}_plate_{i}.jpg"), plate_img)
        
        elapsed = time.time() - start
        
        if save:
            cv2.imwrite(str(self.output_dir / f"{name}_result.jpg"), annotated)
        
        # Print results
        print(f"\n{'='*60}")
        print(f"Image: {name} | Time: {elapsed*1000:.0f}ms")
        print(f"Detections: {len(detections)} | Valid: {valid_count} | Rejected: {rejected_count}")
        print(f"{'='*60}")
        
        for i, r in enumerate(results):
            print(f"\n✅ Plate {i+1}: {r['plate']}")
            print(f"   Detection: {r['det_conf']:.1%} | OCR: {r['ocr_conf']:.1%}")
            if r['state']:
                print(f"   State: {r['state']}")
        
        if rejected_count > 0:
            print(f"\n⚠️  {rejected_count} detection(s) rejected (not valid Indian plates)")
        
        return results, annotated
    
    def process_folder(self, folder_path):
        folder = Path(folder_path)
        images = list(folder.glob("*.jpg")) + list(folder.glob("*.png"))
        print(f"Found {len(images)} images")
        
        all_results = []
        for img in images:
            results, _ = self.process_image(str(img))
            all_results.append({"image": img.name, "plates": results})
        return all_results


# ============================================
# MAIN
# ============================================
def main():
    parser = argparse.ArgumentParser(description="Indian License Plate Recognition")
    parser.add_argument("--image", type=str, help="Image path")
    parser.add_argument("--folder", type=str, help="Folder path")
    parser.add_argument("--model", type=str, default=CONFIG["model_path"])
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--ocr", type=str, default="easyocr", choices=["easyocr", "trocr"],
                        help="OCR engine: 'easyocr' (default) or 'trocr'")
    parser.add_argument("--no-validate", action="store_true", help="Disable Indian validation")
    parser.add_argument("--no-gpu", action="store_true")
    
    args = parser.parse_args()
    CONFIG["confidence"] = args.conf
    
    recognizer = LicensePlateRecognizer(
        model_path=args.model,
        use_gpu=not args.no_gpu,
        validate_indian=not args.no_validate,
        ocr_engine=args.ocr
    )
    
    if args.image:
        recognizer.process_image(args.image)
    elif args.folder:
        recognizer.process_folder(args.folder)
    else:
        print("\nInteractive mode. Enter path (or 'q' to quit):\n")
        while True:
            path = input("Image: ").strip()
            if path.lower() == 'q':
                break
            if os.path.exists(path):
                recognizer.process_image(path)
            else:
                print(f"Not found: {path}")


if __name__ == "__main__":
    main()

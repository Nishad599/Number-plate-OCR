"""
License Plate Recognition with Indian Guardrails - V3
======================================================
YOLO Detection + EasyOCR + Enhanced Indian Plate Validation
- Fixed B/8 confusion (HR88B8888 issue)
- Better two-line plate support (KA 52 DJ 1234 issue)
- Improved preprocessing and noise removal
- Context-aware OCR correction

Run: python plate_recognizer_v3.py --image path/to/image.jpg
     python plate_recognizer_v3.py --test  (to test validator)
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
    "model_path": "runs/detect/license_plate_v3_roboflow/weights/best.pt",
    "confidence": 0.5,
    "save_crops": True,
    "output_dir": "results",
    "validate_indian": True,
    "debug": False,
}


# ============================================
# INDIAN PLATE VALIDATOR (Enhanced)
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

# Updated patterns - more flexible
PLATE_PATTERNS = {
    "standard": r'^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{1,4}$',
    "old_format": r'^[A-Z]{2}\d{1,2}\d{4}$',
    "bharat_series": r'^\d{2}BH\d{4}[A-Z]{2}$',
    "diplomatic": r'^\d{2,3}(CD|CC|UN)\d{1,4}$',
    "military": r'^\d{2,3}[A-Z]\d{5,6}[A-Z]?$',
    "special_number": r'^[A-Z]{2}\d{2}[A-Z]{1,3}\d{4,5}$',
}

# Enhanced correction maps
DIGIT_TO_LETTER = {
    '0': 'O', '1': 'I', '2': 'Z', '4': 'A', '5': 'S', 
    '6': 'G', '8': 'B', '9': 'Q'
}

LETTER_TO_DIGIT = {
    'O': '0', 'I': '1', 'L': '1', 'Z': '2', 'A': '4', 
    'S': '5', 'G': '6', 'B': '8', 'D': '0', 'T': '7',
    'Q': '9', 'U': '0', 'J': '1'
}

# Noise patterns to remove
NOISE_PATTERNS = [
    r'\bIND\b', r'\bINDIA\b', r'\bHSRP\b',
    r'[®™©\*\#\@]',
    r'^\s+', r'\s+$',
]

REJECT_WORDS = [
    'TYPE', 'PLATE', 'NUMBER', 'VEHICLE', 'PRIVATE', 'COMMERCIAL',
    'REGISTRATION', 'CERTIFICATE', 'TEMPORARY', 'TRANSPORT',
]


class IndianPlateValidator:
    """Enhanced validator for Indian license plates"""
    
    @staticmethod
    def clean(text):
        """Remove noise and clean text"""
        if not text:
            return ""
        
        text = text.upper().strip()
        
        # Remove noise patterns
        for pattern in NOISE_PATTERNS:
            text = re.sub(pattern, '', text)
        
        # Remove all non-alphanumeric
        text = re.sub(r'[^A-Z0-9]', '', text)
        
        return text
    
    @staticmethod
    def should_reject(text):
        """Check if text should be rejected"""
        clean = IndianPlateValidator.clean(text)
        
        if len(clean) < 6:
            return True, f"Too short ({len(clean)} chars)"
        if len(clean) > 13:
            return True, f"Too long ({len(clean)} chars)"
        
        letters = sum(1 for c in clean if c.isalpha())
        digits = sum(1 for c in clean if c.isdigit())
        
        if letters > 7:
            return True, f"Too many letters ({letters})"
        if digits < 2:
            return True, f"Too few digits ({digits})"
        if letters == len(clean) or digits == len(clean):
            return True, "All same type"
        
        for word in REJECT_WORDS:
            if word in clean and len(word) > 3:
                return True, f"Contains '{word}'"
        
        return False, ""
    
    @staticmethod
    def smart_correct(text):
        """
        Smart OCR correction using pattern-based structure analysis.
        Tries multiple interpretations and picks the one that matches valid patterns.
        
        Indian plate format: SS DD LLL NNNN
        - SS: 2 letters (state code)
        - DD: 2 digits (district code)
        - LLL: 1-3 letters (series)
        - NNNN: 1-4 digits (number)
        """
        clean_text = IndianPlateValidator.clean(text)
        if len(clean_text) < 6:
            return clean_text
        
        to_letter = {'0': 'O', '8': 'B', '1': 'I', '5': 'S', '6': 'G'}
        to_digit = {'O': '0', 'B': '8', 'I': '1', 'S': '5', 'G': '6', 'D': '0', 'L': '1', 'Z': '2'}
        
        # Try different series lengths (1, 2, 3 letters) and find best match
        best_result = clean_text
        best_score = 0
        
        for series_len in [1, 2, 3]:
            if len(clean_text) < 4 + series_len + 1:  # state(2) + district(2) + series + number(1+)
                continue
            
            state_raw = clean_text[0:2]
            district_raw = clean_text[2:4]
            series_raw = clean_text[4:4+series_len]
            number_raw = clean_text[4+series_len:]
            
            if not number_raw:  # Must have number portion
                continue
            
            # Convert each segment to expected type
            state = ''.join(to_letter.get(c, c) if c.isdigit() else c for c in state_raw)
            district = ''.join(to_digit.get(c, c) if c.isalpha() else c for c in district_raw)
            series = ''.join(to_letter.get(c, c) if c.isdigit() else c for c in series_raw)
            number = ''.join(to_digit.get(c, c) if c.isalpha() else c for c in number_raw)
            
            result = state + district + series + number
            
            # Score this interpretation
            score = 0
            
            # Check if state is valid
            if state in INDIAN_STATE_CODES:
                score += 10
            
            # Check if it matches standard pattern
            pattern = r'^[A-Z]{2}\d{2}[A-Z]{' + str(series_len) + r'}\d{' + str(len(number)) + r'}$'
            if re.match(pattern, result):
                score += 5
            
            # Check overall pattern match
            for p in PLATE_PATTERNS.values():
                if re.match(p, result):
                    score += 5
                    break
            
            # Prefer 4-digit numbers (common format)
            if len(number) == 4 and number.isdigit():
                score += 3
            
            if score > best_score:
                best_score = score
                best_result = result
        
        return best_result
    
    @staticmethod
    def correct_b8_advanced(text):
        """
        Advanced B/8 and similar character confusion correction.
        Uses multiple strategies to find the best interpretation.
        """
        clean_text = IndianPlateValidator.clean(text)
        if len(clean_text) < 6:
            return clean_text
        
        # First try smart correction
        corrected = IndianPlateValidator.smart_correct(clean_text)
        
        # Check if it already matches a valid pattern
        for pattern in PLATE_PATTERNS.values():
            if re.match(pattern, corrected):
                if corrected[:2] in INDIAN_STATE_CODES:
                    return corrected
        
        # If smart correction didn't produce a valid result, 
        # try the original text through smart_correct again
        # (in case the input was already correct)
        original_corrected = IndianPlateValidator.smart_correct(clean_text)
        for pattern in PLATE_PATTERNS.values():
            if re.match(pattern, original_corrected):
                if original_corrected[:2] in INDIAN_STATE_CODES:
                    return original_corrected
        
        # Return the best result we have
        return corrected
    
    @staticmethod
    def get_state(text):
        """Get state from plate text with fuzzy matching"""
        clean = IndianPlateValidator.clean(text)
        if len(clean) < 2:
            return None, None
        
        code = clean[:2]
        
        # Direct match
        if code in INDIAN_STATE_CODES:
            return code, INDIAN_STATE_CODES[code]
        
        # Try digit->letter correction
        corrected_code = ""
        for c in code:
            if c.isdigit() and c in DIGIT_TO_LETTER:
                corrected_code += DIGIT_TO_LETTER[c]
            else:
                corrected_code += c
        
        if corrected_code in INDIAN_STATE_CODES:
            return corrected_code, INDIAN_STATE_CODES[corrected_code]
        
        # Fuzzy match - single character difference
        for state in INDIAN_STATE_CODES:
            diff = sum(c1 != c2 for c1, c2 in zip(code, state))
            if diff == 1:
                return state, INDIAN_STATE_CODES[state]
        
        return None, None
    
    @staticmethod
    def extract_plate_from_noise(text):
        """
        Extract valid plate from noisy OCR output.
        Handles cases where OCR picks up extra characters (like from IND logo).
        Also fixes common character misreads.
        """
        clean = IndianPlateValidator.clean(text)
        if len(clean) < 8:
            return clean
        
        # Common OCR character confusions for state codes
        STATE_CHAR_FIXES = {
            'N': 'H',   # MN -> MH (very common)
            '0': 'O',   # For state codes, 0 should be O
            '1': 'I',   # 1I -> II, but also state codes
            '8': 'B',   # 8R -> BR
            '5': 'S',   # 5K -> SK
            '6': 'G',   # 6J -> GJ, 6A -> GA
        }
        
        # More common states (prioritize these in case of ambiguity)
        COMMON_STATES = {'MH', 'DL', 'KA', 'TN', 'GJ', 'RJ', 'UP', 'HR', 'MP', 'AP', 'TS', 'WB', 'PB'}
        
        candidates = []
        
        # Try different starting positions (to skip noise at beginning)
        for start in range(min(4, len(clean) - 7)):  # Need at least 8 chars for valid plate
            potential = clean[start:]
            state_code = potential[:2]
            
            # Direct match
            if state_code in INDIAN_STATE_CODES:
                score = 10 if state_code in COMMON_STATES else 5
                candidates.append((potential, score, state_code))
            
            # Try fixing common misreads in state code
            chars = list(state_code)
            
            # Try single character fixes
            for i in range(2):
                if chars[i] in STATE_CHAR_FIXES:
                    fixed = list(chars)
                    fixed[i] = STATE_CHAR_FIXES[chars[i]]
                    fixed_state = ''.join(fixed)
                    if fixed_state in INDIAN_STATE_CODES:
                        score = 12 if fixed_state in COMMON_STATES else 6  # Bonus for common states
                        candidates.append((fixed_state + potential[2:], score, fixed_state))
            
            # Try fixing both characters
            fixed_both = ''.join(STATE_CHAR_FIXES.get(c, c) for c in chars)
            if fixed_both != state_code and fixed_both in INDIAN_STATE_CODES:
                score = 11 if fixed_both in COMMON_STATES else 5
                candidates.append((fixed_both + potential[2:], score, fixed_both))
        
        if candidates:
            # Sort by score (higher is better) and return best match
            candidates.sort(key=lambda x: x[1], reverse=True)
            return candidates[0][0]
        
        return clean
    
    @staticmethod
    def match_pattern(text):
        """Match against known plate patterns"""
        clean = IndianPlateValidator.clean(text)
        for name, pattern in PLATE_PATTERNS.items():
            if re.match(pattern, clean):
                return True, name
        return False, ""
    
    @staticmethod
    def format_plate(text):
        """Format plate for display: SS DD LLL NNNN"""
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
        
        # Standard format
        state = clean[:2]
        rest = clean[2:]
        
        # Extract district
        district = ""
        i = 0
        while i < len(rest) and i < 2 and rest[i].isdigit():
            district += rest[i]
            i += 1
        rest = rest[i:]
        
        # Extract series
        series = ""
        i = 0
        while i < len(rest) and i < 3 and rest[i].isalpha():
            series += rest[i]
            i += 1
        number = rest[i:]
        
        parts = [p for p in [state, district, series, number] if p]
        return ' '.join(parts)
    
    @staticmethod
    def validate(text, debug=False):
        """Full validation pipeline"""
        result = {
            "is_valid": False,
            "original": text,
            "corrected": "",
            "formatted": "",
            "state_code": None,
            "state_name": None,
            "plate_type": None,
            "rejection_reason": None,
        }
        
        if not text:
            result["rejection_reason"] = "Empty"
            return result
        
        # Clean
        cleaned = IndianPlateValidator.clean(text)
        
        # Extract plate from noisy OCR (handles IND logo noise, etc.)
        cleaned = IndianPlateValidator.extract_plate_from_noise(cleaned)
        
        if debug:
            print(f"  [DEBUG] After noise extraction: {cleaned}")
        
        # Basic rejection checks
        reject, reason = IndianPlateValidator.should_reject(cleaned)
        if reject:
            result["rejection_reason"] = reason
            if debug:
                print(f"  [DEBUG] Rejected: {reason}")
            return result
        
        # Smart correction with B/8 handling
        corrected = IndianPlateValidator.correct_b8_advanced(cleaned)
        result["corrected"] = corrected
        
        if debug:
            print(f"  [DEBUG] Original: {text}")
            print(f"  [DEBUG] Cleaned: {cleaned}")
            print(f"  [DEBUG] Corrected: {corrected}")
        
        # Check for special formats first
        # Note: Only check for diplomatic codes (CD, CC, UN) at specific positions
        # They appear after 2-3 digits at the START: e.g., "123CD456" not "MP04CC2688"
        is_bharat = 'BH' in corrected and re.match(r'^\d{2}BH\d{4}[A-Z]{2}$', corrected)
        is_diplomatic = bool(re.match(r'^\d{2,3}(CD|CC|UN)\d{1,4}$', corrected))
        is_military = bool(re.match(r'^\d{2,3}[A-Z]\d{5,6}[A-Z]?$', corrected))
        is_special = is_bharat or is_diplomatic or is_military
        
        if not is_special:
            state_code, state_name = IndianPlateValidator.get_state(corrected)
            if not state_code:
                result["rejection_reason"] = f"Invalid state: {corrected[:2]}"
                if debug:
                    print(f"  [DEBUG] Invalid state: {corrected[:2]}")
                return result
            result["state_code"] = state_code
            result["state_name"] = state_name
        
        # Pattern matching
        matches, plate_type = IndianPlateValidator.match_pattern(corrected)
        if matches:
            result["is_valid"] = True
            result["plate_type"] = plate_type
            result["formatted"] = IndianPlateValidator.format_plate(corrected)
        else:
            # Accept if state is valid and structure is reasonable
            if result["state_code"]:
                digits = sum(1 for c in corrected if c.isdigit())
                letters = sum(1 for c in corrected if c.isalpha())
                if 3 <= digits <= 6 and 2 <= letters <= 5:
                    result["is_valid"] = True
                    result["plate_type"] = "non_standard"
                    result["formatted"] = IndianPlateValidator.format_plate(corrected)
                else:
                    result["rejection_reason"] = "Invalid format"
            else:
                result["rejection_reason"] = "Invalid format"
        
        if debug:
            print(f"  [DEBUG] Valid: {result['is_valid']}, Type: {result['plate_type']}")
        
        return result


# ============================================
# OCR ENGINE
# ============================================
class EasyOCREngine:
    """EasyOCR-based text recognition"""
    def __init__(self, use_gpu=True):
        import easyocr
        print("Loading EasyOCR...")
        self.reader = easyocr.Reader(['en'], gpu=use_gpu, verbose=False)
        print("EasyOCR ready!")
    
    def read(self, image, detail=False):
        """Read text from image"""
        try:
            results = self.reader.readtext(image, detail=1)
            if results:
                if detail:
                    return results
                texts = [r[1] for r in results]
                confs = [r[2] for r in results]
                return " ".join(texts), float(np.mean(confs))
        except Exception as e:
            print(f"EasyOCR Error: {e}")
        return ("", 0.0) if not detail else []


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
    
    def read(self, image, detail=False):
        import torch
        try:
            if isinstance(image, np.ndarray):
                if len(image.shape) == 2:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                elif image.shape[2] == 3:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(image)
            else:
                pil_image = image
            
            pixel_values = self.processor(images=pil_image, return_tensors="pt").pixel_values
            pixel_values = pixel_values.to(self.device)
            
            with torch.no_grad():
                generated_ids = self.model.generate(pixel_values, max_length=32, num_beams=4)
            
            text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            return (text.strip(), 0.85) if not detail else [(None, text.strip(), 0.85)]
        except Exception as e:
            print(f"TrOCR Error: {e}")
        return ("", 0.0) if not detail else []


# ============================================
# PREPROCESSING (Enhanced)
# ============================================
def preprocess_plate(image, debug=False):
    """Enhanced preprocessing pipeline"""
    processed = {"original": image.copy()}
    
    h, w = image.shape[:2]
    
    # Upscale small images
    if w < 300:
        scale = 300 / w
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    processed["resized"] = image.copy()
    
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    processed["gray"] = gray
    
    # Denoise
    denoised = cv2.bilateralFilter(gray, 11, 17, 17)
    
    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    processed["enhanced"] = enhanced
    
    # Otsu threshold
    _, otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    processed["otsu"] = otsu
    
    # Adaptive threshold
    adaptive = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, 31, 10)
    processed["adaptive"] = adaptive
    
    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    morph = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel)
    morph = cv2.morphologyEx(morph, cv2.MORPH_OPEN, kernel)
    processed["morph"] = morph
    
    # Sharpening
    kernel_sharp = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    sharpened = cv2.filter2D(enhanced, -1, kernel_sharp)
    processed["sharpened"] = sharpened
    
    # Invert if dark background
    if np.mean(enhanced) < 127:
        processed["inverted"] = cv2.bitwise_not(enhanced)
    
    return processed


def deskew_plate(image):
    """Correct skewed plates"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50,
                            minLineLength=image.shape[1]//4, maxLineGap=10)
    
    if lines is None:
        return image
    
    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) < 45:
            angles.append(angle)
    
    if not angles:
        return image
    
    median_angle = np.median(angles)
    
    if abs(median_angle) > 1.0:
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h), 
                                  flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REPLICATE)
        return rotated
    
    return image


def is_two_line_plate(image):
    """Detect if plate is two-line format"""
    h, w = image.shape[:2]
    aspect = w / h if h > 0 else 0
    
    # Two-line: aspect ratio 1.5-2.5
    # Single-line: aspect ratio 3.5-5.5
    return aspect < 3.0


def split_two_line_plate(image):
    """Split two-line plate into top and bottom halves"""
    h, w = image.shape[:2]
    
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Find horizontal split using projection
    horizontal_proj = np.sum(gray, axis=1)
    
    # Find minimum in middle third
    start = h // 3
    end = 2 * h // 3
    mid_proj = horizontal_proj[start:end]
    
    if len(mid_proj) > 0:
        split_point = start + np.argmin(mid_proj)
    else:
        split_point = h // 2
    
    # Add overlap
    overlap = 5
    top = image[:split_point + overlap, :]
    bottom = image[split_point - overlap:, :]
    
    return top, bottom


# ============================================
# MAIN RECOGNIZER
# ============================================
class LicensePlateRecognizer:
    def __init__(self, model_path=None, use_gpu=True, validate_indian=True, ocr_engine="easyocr"):
        model_path = model_path or CONFIG["model_path"]
        print(f"Loading YOLO: {model_path}")
        self.yolo = YOLO(model_path)
        print("YOLO ready!")
        
        if ocr_engine.lower() == "trocr":
            self.ocr = TrOCREngine(use_gpu=use_gpu)
        else:
            self.ocr = EasyOCREngine(use_gpu=use_gpu)
        
        self.validate_indian = validate_indian
        self.output_dir = Path(CONFIG["output_dir"])
        self.output_dir.mkdir(exist_ok=True)
        
        print(f"Indian validation: {'ENABLED ✅' if validate_indian else 'DISABLED'}")
    
    def detect(self, image):
        """Detect license plates in image"""
        results = self.yolo(image, conf=CONFIG["confidence"], verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                detections.append({"bbox": (x1, y1, x2, y2), "conf": conf})
        return detections
    
    def crop(self, image, bbox, pad=5):
        """Crop plate region with padding"""
        x1, y1, x2, y2 = bbox
        h, w = image.shape[:2]
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
        return image[y1:y2, x1:x2]
    
    def read_plate_multipass(self, plate_img, debug=False):
        """
        Multi-pass OCR with preprocessing variants.
        Handles both single and two-line plates.
        """
        # Deskew first
        plate_img = deskew_plate(plate_img)
        
        # Check for two-line plate
        if is_two_line_plate(plate_img):
            if debug:
                print("  [DEBUG] Detected two-line plate")
            
            top, bottom = split_two_line_plate(plate_img)
            
            # Read both halves
            top_text, top_conf = self._read_single(top, debug)
            bottom_text, bottom_conf = self._read_single(bottom, debug)
            
            # Combine
            combined = top_text + bottom_text
            avg_conf = (top_conf + bottom_conf) / 2 if (top_conf > 0 and bottom_conf > 0) else max(top_conf, bottom_conf)
            
            if debug:
                print(f"  [DEBUG] Two-line: '{top_text}' + '{bottom_text}' = '{combined}'")
            
            return combined, avg_conf
        
        return self._read_single(plate_img, debug)
    
    def _read_single(self, plate_img, debug=False):
        """Read single plate region with multiple preprocessing attempts"""
        processed = preprocess_plate(plate_img)
        
        candidates = []
        
        versions_to_try = ["resized", "enhanced", "otsu", "adaptive", "morph", "sharpened"]
        if "inverted" in processed:
            versions_to_try.append("inverted")
        
        for version in versions_to_try:
            if version not in processed:
                continue
            
            text, conf = self.ocr.read(processed[version])
            
            if text:
                clean_text = IndianPlateValidator.clean(text)
                validation = IndianPlateValidator.validate(text, debug=False)
                
                candidates.append({
                    "text": text,
                    "clean": clean_text,
                    "conf": conf,
                    "valid": validation["is_valid"],
                    "corrected": validation.get("corrected", clean_text),
                    "formatted": validation.get("formatted", clean_text),
                    "version": version
                })
                
                if debug:
                    print(f"  [DEBUG] {version}: '{clean_text}' conf={conf:.2f} valid={validation['is_valid']}")
        
        # Priority: valid plates first, then by confidence
        valid_candidates = [c for c in candidates if c["valid"]]
        
        if valid_candidates:
            best = max(valid_candidates, key=lambda x: x["conf"])
            return best["corrected"], best["conf"]
        
        # No valid - return highest confidence
        if candidates:
            best = max(candidates, key=lambda x: x["conf"])
            return best["clean"], best["conf"]
        
        return "", 0.0
    
    def process_image(self, image_path, save=True):
        """Process single image"""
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
        
        debug = CONFIG.get("debug", False)
        
        for i, det in enumerate(detections):
            bbox = det["bbox"]
            det_conf = det["conf"]
            
            if debug:
                print(f"\n[DEBUG] Detection {i+1}: bbox={bbox}, conf={det_conf:.2%}")
            
            plate_img = self.crop(image, bbox)
            raw_text, ocr_conf = self.read_plate_multipass(plate_img, debug=debug)
            
            if debug:
                print(f"  [DEBUG] Raw OCR: '{raw_text}' conf={ocr_conf:.2f}")
            
            if self.validate_indian:
                validation = IndianPlateValidator.validate(raw_text, debug=debug)
                
                if validation["is_valid"]:
                    plate_text = validation["formatted"]
                    state_name = validation["state_name"]
                    plate_type = validation["plate_type"]
                    valid_count += 1
                else:
                    if debug:
                        print(f"  [DEBUG] REJECTED: {validation['rejection_reason']}")
                    rejected_count += 1
                    continue
            else:
                plate_text = raw_text
                state_name = None
                plate_type = None
            
            results.append({
                "plate": plate_text,
                "raw": raw_text,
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
            if r.get('raw') and r['raw'] != r['plate']:
                print(f"   (Raw OCR: {r['raw']})")
        
        if rejected_count > 0:
            print(f"\n⚠️  {rejected_count} detection(s) rejected (not valid Indian plates)")
        
        return results, annotated
    
    def process_folder(self, folder_path):
        """Process all images in folder"""
        folder = Path(folder_path)
        images = list(folder.glob("*.jpg")) + list(folder.glob("*.png")) + list(folder.glob("*.jpeg"))
        print(f"Found {len(images)} images")
        
        all_results = []
        for img in images:
            results, _ = self.process_image(str(img))
            all_results.append({"image": img.name, "plates": results})
        return all_results


# ============================================
# QUICK TEST FUNCTIONS
# ============================================
def test_validator():
    """Test the validator with known problematic cases"""
    test_cases = [
        # (input, expected_output)
        ("HR88B8888", "HR 88 B 8888"),      # B/8 confusion fix
        ("HR88BBB88", "HR 88 B 8888"),      # Multiple B/8 - should correct
        ("KA52DJ1234", "KA 52 DJ 1234"),    # Standard format
        ("KA*52DJ1234", "KA 52 DJ 1234"),   # With noise
        ("MH12AB1234", "MH 12 AB 1234"),    # Standard
        ("DL1CAB1234", "DL 1 CAB 1234"),    # Single digit district
        ("22BH1234AA", "22 BH 1234 AA"),    # Bharat series
        ("TN01AB1234", "TN 01 AB 1234"),    # Tamil Nadu
        ("GJ05CK1234", "GJ 05 CK 1234"),    # Gujarat
    ]
    
    print("\n" + "="*60)
    print("VALIDATOR TEST - B/8 Confusion & Format Handling")
    print("="*60)
    
    passed = 0
    failed = 0
    
    for raw, expected in test_cases:
        result = IndianPlateValidator.validate(raw, debug=False)
        formatted = result.get('formatted', '')
        
        # Check if result matches expected (ignoring extra spaces)
        match = formatted.replace(' ', '') == expected.replace(' ', '')
        status = "✅ PASS" if match and result["is_valid"] else "❌ FAIL"
        
        if match and result["is_valid"]:
            passed += 1
        else:
            failed += 1
        
        print(f"\n{status}")
        print(f"   Input:     '{raw}'")
        print(f"   Corrected: '{result.get('corrected', 'N/A')}'")
        print(f"   Formatted: '{formatted}'")
        print(f"   Expected:  '{expected}'")
        if result.get("state_name"):
            print(f"   State: {result['state_name']}")
        if result.get("rejection_reason"):
            print(f"   Rejected: {result['rejection_reason']}")
    
    print(f"\n{'='*60}")
    print(f"Results: {passed} passed, {failed} failed")
    print(f"{'='*60}")


# ============================================
# MAIN
# ============================================
def main():
    parser = argparse.ArgumentParser(description="Indian License Plate Recognition V3")
    parser.add_argument("--image", type=str, help="Image path")
    parser.add_argument("--folder", type=str, help="Folder path")
    parser.add_argument("--model", type=str, default=CONFIG["model_path"])
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--ocr", type=str, default="easyocr", choices=["easyocr", "trocr"])
    parser.add_argument("--no-validate", action="store_true", help="Disable Indian validation")
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument("--debug", action="store_true", help="Enable debug output")
    parser.add_argument("--test", action="store_true", help="Run validator tests")
    
    args = parser.parse_args()
    CONFIG["confidence"] = args.conf
    CONFIG["debug"] = args.debug
    
    if args.test:
        test_validator()
        return
    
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
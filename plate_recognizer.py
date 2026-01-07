"""
License Plate Recognition Pipeline
===================================
YOLO Detection + PaddleOCR Text Extraction
Run: python plate_recognizer.py --image path/to/image.jpg
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import argparse
import re
import time
import os


# ============================================
# CONFIGURATION
# ============================================
CONFIG = {
    "model_path": "runs/detect/license_plate_v2_indian/weights/best.pt",
    "confidence": 0.5,
    "save_crops": True,
    "output_dir": "results",
}


# ============================================
# EASYOCR ENGINE
# ============================================
class PlateOCR:
    """EasyOCR wrapper for license plate reading"""
    
    def __init__(self, use_gpu=True):
        import easyocr
        print("Loading EasyOCR...")
        self.reader = easyocr.Reader(['en'], gpu=use_gpu, verbose=False)
        print("EasyOCR ready!")
    
    def read(self, image):
        """Read text from image"""
        try:
            results = self.reader.readtext(image)
            if results:
                texts = []
                confidences = []
                for (bbox, text, conf) in results:
                    texts.append(text)
                    confidences.append(conf)
                return " ".join(texts), float(np.mean(confidences))
        except Exception as e:
            print(f"OCR Error: {e}")
        return "", 0.0


# ============================================
# IMAGE PREPROCESSING
# ============================================
def preprocess_plate(image):
    """
    Preprocess cropped plate image for better OCR
    Returns multiple versions for OCR attempts
    """
    processed = {}
    
    # Original
    processed["original"] = image.copy()
    
    # Resize if too small
    h, w = image.shape[:2]
    if w < 200:
        scale = 200 / w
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
    processed["denoised"] = denoised
    
    # Increase contrast using CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    processed["enhanced"] = enhanced
    
    # Sharpen
    kernel = np.array([[-1, -1, -1],
                       [-1,  9, -1],
                       [-1, -1, -1]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)
    processed["sharpened"] = sharpened
    
    # Binary threshold
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    processed["binary"] = binary
    
    # Inverse binary (white text on black)
    binary_inv = cv2.bitwise_not(binary)
    processed["binary_inv"] = binary_inv
    
    return processed


# ============================================
# TEXT CLEANING
# ============================================
def clean_plate_text(text):
    """Clean and format detected plate text"""
    if not text:
        return ""
    
    # Convert to uppercase
    text = text.upper()
    
    # Remove unwanted characters
    text = re.sub(r'[^A-Z0-9\-\s]', '', text)
    
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def validate_indian_plate(text):
    """
    Check if text matches Indian plate format
    Format: SS NN XX NNNN (e.g., MH12AB1234)
    """
    clean = re.sub(r'[\s\-]', '', text)
    pattern = r'^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{1,4}$'
    return bool(re.match(pattern, clean))


# ============================================
# MAIN RECOGNIZER CLASS
# ============================================
class LicensePlateRecognizer:
    """Complete License Plate Recognition Pipeline"""
    
    def __init__(self, model_path=None, use_gpu=True):
        # Load YOLO model
        model_path = model_path or CONFIG["model_path"]
        print(f"Loading YOLO model: {model_path}")
        self.yolo = YOLO(model_path)
        print("YOLO model loaded!")
        
        # Load OCR
        self.ocr = PlateOCR(use_gpu=use_gpu)
        
        # Create output directory
        self.output_dir = Path(CONFIG["output_dir"])
        self.output_dir.mkdir(exist_ok=True)
    
    def detect_plates(self, image):
        """Detect license plates in image using YOLO"""
        results = self.yolo(image, conf=CONFIG["confidence"], verbose=False)
        
        detections = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                detections.append({
                    "bbox": (x1, y1, x2, y2),
                    "confidence": conf
                })
        
        return detections
    
    def crop_plate(self, image, bbox, padding=5):
        """Crop plate region with optional padding"""
        x1, y1, x2, y2 = bbox
        h, w = image.shape[:2]
        
        # Add padding
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)
        
        return image[y1:y2, x1:x2]
    
    def read_plate(self, plate_image):
        """Read text from plate image using OCR"""
        # Preprocess
        processed = preprocess_plate(plate_image)
        
        # Try OCR on different preprocessed versions
        best_text = ""
        best_conf = 0.0
        
        # Try multiple versions
        versions_to_try = ["resized", "enhanced", "sharpened", "gray"]
        
        for version in versions_to_try:
            if version in processed:
                text, conf = self.ocr.read(processed[version])
                if conf > best_conf and len(text) > 0:
                    best_text = text
                    best_conf = conf
        
        return clean_plate_text(best_text), best_conf
    
    def process_image(self, image_path, save_result=True):
        """
        Process a single image
        Returns: list of detected plates with text
        """
        # Load image
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
            image_name = Path(image_path).stem
        else:
            image = image_path
            image_name = "frame"
        
        if image is None:
            print(f"Error: Could not load image")
            return [], None
        
        start_time = time.time()
        
        # Detect plates
        detections = self.detect_plates(image)
        
        results = []
        annotated = image.copy()
        
        for i, det in enumerate(detections):
            bbox = det["bbox"]
            det_conf = det["confidence"]
            
            # Crop plate
            plate_img = self.crop_plate(image, bbox)
            
            # Read text
            plate_text, ocr_conf = self.read_plate(plate_img)
            
            # Store result
            result = {
                "plate_number": plate_text,
                "detection_confidence": det_conf,
                "ocr_confidence": ocr_conf,
                "bbox": bbox,
                "is_valid_indian": validate_indian_plate(plate_text)
            }
            results.append(result)
            
            # Draw on image
            x1, y1, x2, y2 = bbox
            color = (0, 255, 0) if plate_text else (0, 0, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Add text label
            label = f"{plate_text} ({det_conf:.0%})"
            cv2.putText(annotated, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Save crop
            if CONFIG["save_crops"]:
                crop_path = self.output_dir / f"{image_name}_plate_{i}.jpg"
                cv2.imwrite(str(crop_path), plate_img)
        
        elapsed = time.time() - start_time
        
        # Save annotated image
        if save_result:
            result_path = self.output_dir / f"{image_name}_result.jpg"
            cv2.imwrite(str(result_path), annotated)
            print(f"Result saved: {result_path}")
        
        # Print results
        print(f"\n{'='*50}")
        print(f"Image: {image_name}")
        print(f"Time: {elapsed*1000:.1f}ms")
        print(f"Plates found: {len(results)}")
        print(f"{'='*50}")
        
        for i, r in enumerate(results):
            print(f"\nPlate {i+1}:")
            print(f"  Number: {r['plate_number'] or 'Not readable'}")
            print(f"  Detection Confidence: {r['detection_confidence']:.1%}")
            print(f"  OCR Confidence: {r['ocr_confidence']:.1%}")
            if r['is_valid_indian']:
                print(f"  Format: Valid Indian Plate")
        
        return results, annotated
    
    def process_folder(self, folder_path):
        """Process all images in a folder"""
        folder = Path(folder_path)
        extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        
        images = [f for f in folder.iterdir() 
                  if f.suffix.lower() in extensions]
        
        print(f"Found {len(images)} images in {folder}")
        
        all_results = []
        for img_path in images:
            results, _ = self.process_image(str(img_path))
            all_results.append({
                "image": img_path.name,
                "plates": results
            })
        
        return all_results
    
    def process_video(self, video_path, output_path=None):
        """Process video file"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Output video writer
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process every 3rd frame for speed
            if frame_count % 3 == 0:
                results, annotated = self.process_image(frame, save_result=False)
                
                if output_path:
                    out.write(annotated)
                
                # Display
                cv2.imshow("License Plate Recognition", annotated)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        if output_path:
            out.release()
        cv2.destroyAllWindows()


# ============================================
# MAIN
# ============================================
def main():
    parser = argparse.ArgumentParser(description="License Plate Recognition")
    parser.add_argument("--image", type=str, help="Path to image file")
    parser.add_argument("--folder", type=str, help="Path to folder with images")
    parser.add_argument("--video", type=str, help="Path to video file")
    parser.add_argument("--model", type=str, default=CONFIG["model_path"], 
                       help="Path to YOLO model")
    parser.add_argument("--conf", type=float, default=0.5, 
                       help="Detection confidence threshold")
    parser.add_argument("--no-gpu", action="store_true", 
                       help="Disable GPU for OCR")
    
    args = parser.parse_args()
    
    # Update config
    CONFIG["confidence"] = args.conf
    
    # Initialize recognizer
    recognizer = LicensePlateRecognizer(
        model_path=args.model,
        use_gpu=not args.no_gpu
    )
    
    if args.image:
        recognizer.process_image(args.image)
    elif args.folder:
        recognizer.process_folder(args.folder)
    elif args.video:
        output = str(Path(args.video).stem) + "_output.mp4"
        recognizer.process_video(args.video, output)
    else:
        # Interactive mode
        print("\nNo input specified. Running in interactive mode.")
        print("Enter image path (or 'q' to quit):\n")
        
        while True:
            path = input("Image path: ").strip()
            if path.lower() == 'q':
                break
            if os.path.exists(path):
                recognizer.process_image(path)
            else:
                print(f"File not found: {path}")


if __name__ == "__main__":
    main()

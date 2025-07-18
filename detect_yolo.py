import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
import torch
import json
import argparse
import logging
from datetime import datetime
import shutil

# ===== SETUP LOGGING =====
def setup_logging():
    """Setup logging configuration"""
    os.makedirs('logs', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f'logs/yolo_detect_{timestamp}.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

logger = setup_logging()

# Check if CUDA is available
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
logger.info(f"Using device: {DEVICE}")

# Paths for the models
YOLO_MODEL_PATH = "best_model.pt"  # YOLOv8 model for detection
OCR_MODEL_PATH = "models/best_model.pth"  # Original OCR model for classification
CLASS_NAMES_PATH = "models/class_names.json"  # Class names for OCR model

class JavaneseOCRProcessor:
    def __init__(self, yolo_model_path=YOLO_MODEL_PATH, ocr_model_path=OCR_MODEL_PATH, 
                 class_names_path=CLASS_NAMES_PATH):
        """Initialize the Javanese OCR processor with both YOLO and classification models"""
        # Load the YOLO model for detection
        if os.path.exists(yolo_model_path):
            try:
                self.yolo_model = YOLO(yolo_model_path)
                logger.info(f"YOLO model loaded successfully from {yolo_model_path}")
            except Exception as e:
                logger.error(f"Failed to load YOLO model: {e}")
                self.yolo_model = None
        else:
            logger.warning(f"YOLO model not found at {yolo_model_path}")
            self.yolo_model = None
        
        # Load the OCR classification model if available (for additional validation)
        self.ocr_model = None
        self.class_names = None
        
        if os.path.exists(ocr_model_path) and os.path.exists(class_names_path):
            try:
                # Load class names
                with open(class_names_path, 'r') as f:
                    self.class_names = json.load(f)
                logger.info(f"Loaded {len(self.class_names)} class names from {class_names_path}")
                
                # Load classification model (optional - can be implemented later if needed)
                # This would be used to verify YOLO detections or handle unclear cases
                logger.info("OCR classification model available but not loaded (not needed for basic detection)")
            except Exception as e:
                logger.error(f"Error loading classification resources: {e}")
        else:
            logger.warning("OCR classification resources not found (not required for basic detection)")
    
    def preprocess_image(self, image):
        """Preprocess image for better detection results"""
        if isinstance(image, str) and os.path.exists(image):
            # Load from path if a string path is provided
            image = cv2.imread(image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif isinstance(image, Image.Image):
            # Convert PIL image to numpy array
            image = np.array(image)
        
        # Optional: Apply preprocessing like contrast enhancement
        # image = cv2.convertScaleAbs(image, alpha=1.2, beta=10)
        
        return image
    
    def detect_characters(self, image, conf_threshold=0.25, iou_threshold=0.45):
        """Detect Javanese characters in the image using YOLOv8 model"""
        if self.yolo_model is None:
            logger.error("YOLO model not loaded, cannot perform detection")
            return [], None
        
        # Preprocess the image
        processed_image = self.preprocess_image(image)
        
        # Run YOLO detection
        results = self.yolo_model.predict(
            source=processed_image,
            conf=conf_threshold,
            iou=iou_threshold,
            verbose=False
        )
        
        # Extract detection results
        detected_chars = []
        
        if len(results) > 0:
            result = results[0]  # Get the first result (single image)
            
            # Get boxes, confidence scores and class IDs
            boxes = result.boxes.xyxy.cpu().numpy() if len(result.boxes) > 0 else np.array([])
            confs = result.boxes.conf.cpu().numpy() if len(result.boxes) > 0 else np.array([])
            cls_ids = result.boxes.cls.cpu().numpy().astype(int) if len(result.boxes) > 0 else np.array([])
            
            # Get class names from the model
            class_names = result.names
            
            # Sort detections by x-coordinate for left-to-right reading
            if len(boxes) > 0:
                # Create a list of (box, conf, cls_id) tuples
                detections = [(box, conf, cls_id) for box, conf, cls_id in zip(boxes, confs, cls_ids)]
                
                # Sort by x-coordinate (left to right)
                detections.sort(key=lambda x: x[0][0])  # Sort by the left x-coordinate
                
                # Create detection information
                for box, conf, cls_id in detections:
                    x1, y1, x2, y2 = map(int, box)
                    class_name = class_names[cls_id]
                    
                    detected_chars.append({
                        'class_id': int(cls_id),
                        'class_name': class_name,
                        'confidence': float(conf),
                        'box': [int(x1), int(y1), int(x2), int(y2)]
                    })
        
        # Create visualization image with bounding boxes
        vis_image = self.create_visualization(processed_image, detected_chars)
        
        return detected_chars, vis_image
    
    def create_visualization(self, image, detections, draw_confidence=True):
        """Create visualization of detected characters with bounding boxes and labels"""
        # Convert numpy array to PIL Image for drawing
        if isinstance(image, np.ndarray):
            vis_image = Image.fromarray(image)
        elif isinstance(image, Image.Image):
            vis_image = image.copy()
        else:
            logger.error(f"Unsupported image type: {type(image)}")
            return None
        
        draw = ImageDraw.Draw(vis_image)
        
        # Try to load a font, or use default if not available
        try:
            font = ImageFont.truetype("arial.ttf", 20)
        except IOError:
            font = ImageFont.load_default()
        
        # Colors for different classes (using a fixed palette for consistency)
        colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), 
            (0, 255, 255), (255, 0, 255), (128, 0, 0), (0, 128, 0),
            (0, 0, 128), (128, 128, 0), (0, 128, 128), (128, 0, 128),
            (64, 0, 0), (0, 64, 0), (0, 0, 64), (64, 64, 0),
            (0, 64, 64), (64, 0, 64), (192, 0, 0), (0, 192, 0)
        ]
        
        # Draw each detection
        for i, det in enumerate(detections):
            cls_id = det['class_id']
            box = det['box']
            conf = det['confidence']
            label = det['class_name']
            
            # Select color based on class ID
            color_idx = cls_id % len(colors)
            color = colors[color_idx]
            
            # Draw bounding box
            draw.rectangle(box, outline=color, width=3)
            
            # Draw label with confidence
            if draw_confidence:
                text = f"{label} ({conf:.2f})"
            else:
                text = label
            
            # Calculate text position (above the bounding box)
            text_x = box[0]
            text_y = box[1] - 25 if box[1] > 25 else box[1]
            
            # Draw text background
            text_width, text_height = draw.textsize(text, font=font) if hasattr(draw, 'textsize') else (len(text) * 10, 20)
            draw.rectangle([text_x, text_y, text_x + text_width, text_y + text_height], fill=color)
            
            # Draw text
            draw.text((text_x, text_y), text, fill=(255, 255, 255), font=font)
        
        return vis_image
    
    def process_image(self, image, conf_threshold=0.25, iou_threshold=0.45):
        """Process an image and return detections and visualization"""
        detections, vis_image = self.detect_characters(image, conf_threshold, iou_threshold)
        
        # Extract character sequence
        char_sequence = [det['class_name'] for det in detections]
        
        # Create translated text (from Javanese script to Latin)
        translated_text = ' '.join(char_sequence)
        
        return {
            'detections': detections,
            'character_sequence': char_sequence,
            'translated_text': translated_text,
            'visualization': vis_image
        }

def test_detection(model_path, image_path, conf_threshold=0.25, save_output=True):
    """Test detection on a single image"""
    processor = JavaneseOCRProcessor(yolo_model_path=model_path)
    
    # Check if the processor was initialized successfully
    if processor.yolo_model is None:
        logger.error("Failed to initialize the processor. Exiting.")
        return False
    
    # Load and process the image
    try:
        image = Image.open(image_path)
        logger.info(f"Processing image: {image_path}")
        
        # Process the image
        result = processor.process_image(image, conf_threshold=conf_threshold)
        
        # Print detection results
        logger.info(f"Detected {len(result['detections'])} characters")
        logger.info(f"Character sequence: {result['character_sequence']}")
        logger.info(f"Translated text: {result['translated_text']}")
        
        # Save the visualization if requested
        if save_output and result['visualization'] is not None:
            os.makedirs('outputs', exist_ok=True)
            output_path = os.path.join('outputs', f"detected_{os.path.basename(image_path)}")
            result['visualization'].save(output_path)
            logger.info(f"Saved visualization to {output_path}")
        
        return True
    
    except Exception as e:
        logger.error(f"Error processing image: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Test YOLOv8 Javanese OCR detection")
    parser.add_argument('--model', type=str, default='best_model.pt', help='Path to YOLOv8 model file')
    parser.add_argument('--image', type=str, required=True, help='Path to input image for testing')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold (0-1)')
    parser.add_argument('--no-save', action='store_false', dest='save_output', 
                      help='Do not save visualization output')
    
    args = parser.parse_args()
    
    # Test detection
    test_detection(args.model, args.image, args.conf, args.save_output)

if __name__ == "__main__":
    main()

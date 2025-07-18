import gradio as gr
import os
import numpy as np
from PIL import Image
import torch
import logging
from datetime import datetime
from detect_yolo import JavaneseOCRProcessor

# ===== SETUP LOGGING =====
def setup_logging():
    """Setup logging configuration"""
    os.makedirs('logs', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f'logs/gradio_app_{timestamp}.log'),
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

# Initialize the OCR processor
try:
    processor = JavaneseOCRProcessor(yolo_model_path=YOLO_MODEL_PATH)
    logger.info("OCR processor initialized successfully")
except Exception as e:
    logger.error(f"Error initializing OCR processor: {e}")
    processor = None

def process_image(input_image, conf_threshold=0.25):
    """Process the input image and return the detection results"""
    if input_image is None:
        return None, "No image provided. Please upload an image.", ""
    
    if processor is None or processor.yolo_model is None:
        return None, "OCR model is not properly loaded. Please check logs.", ""
    
    try:
        # Process the image
        result = processor.process_image(input_image, conf_threshold=conf_threshold)
        
        # Prepare output
        vis_image = result['visualization']
        detected_chars = result['character_sequence']
        translated_text = result['translated_text']
        
        # Prepare detailed output
        detections_text = ""
        for i, det in enumerate(result['detections']):
            detections_text += f"{i+1}. {det['class_name']} (Confidence: {det['confidence']:.2f})\n"
        
        return vis_image, translated_text, detections_text
    
    except Exception as e:
        logger.error(f"Error processing image: {e}")
        return None, f"Error processing image: {str(e)}", ""

def create_demo():
    """Create Gradio demo for Javanese OCR"""
    with gr.Blocks(title="Aksara Jawa OCR") as demo:
        gr.Markdown("# Aksara Jawa OCR dengan YOLOv8")
        gr.Markdown("Upload gambar berisi aksara Jawa untuk mendeteksi dan menerjemahkan ke huruf latin.")
        
        with gr.Row():
            with gr.Column():
                # Input components
                input_image = gr.Image(
                    label="Upload Gambar Aksara Jawa", 
                    type="pil",
                    sources=["upload", "webcam", "clipboard"]
                )
                
                conf_slider = gr.Slider(
                    label="Confidence Threshold", 
                    minimum=0.1, 
                    maximum=0.9, 
                    value=0.25, 
                    step=0.05
                )
                
                submit_btn = gr.Button("Proses Gambar")
            
            with gr.Column():
                # Output components
                output_image = gr.Image(label="Hasil Deteksi")
                output_text = gr.Textbox(label="Hasil Terjemahan", lines=2)
                output_details = gr.Textbox(label="Detail Karakter Terdeteksi", lines=10)
        
        # Set up the processing function
        submit_btn.click(
            fn=process_image,
            inputs=[input_image, conf_slider],
            outputs=[output_image, output_text, output_details]
        )
        
        # Examples section
        example_folder = "example_images"
        examples = []
        
        # Check if examples directory exists and has images
        if os.path.exists(example_folder):
            image_files = [f for f in os.listdir(example_folder) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            if image_files:
                # Add up to 5 examples
                for img_file in image_files[:5]:
                    img_path = os.path.join(example_folder, img_file)
                    examples.append([img_path])
        
        if examples:
            gr.Examples(
                examples=examples,
                inputs=input_image,
                outputs=[output_image, output_text, output_details],
                fn=lambda x: process_image(x),
                cache_examples=True
            )
    
    return demo

if __name__ == "__main__":
    # Create and launch the demo
    demo = create_demo()
    
    # Launch with share=True to create a public link
    logger.info("Starting Gradio app...")
    demo.launch(share=True)

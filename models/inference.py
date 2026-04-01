import os
import cv2
import numpy as np
import base64
import json
from PIL import Image, ImageEnhance
import sys
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import OCR models
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from florence_2_inference import VisionLanguageModel
    from phi3_5_inference import TextExtractionModel_Phi_3_Model
except ImportError as e:
    logger.warning(f"Could not import OCR models: {e}")
    VisionLanguageModel = None
    TextExtractionModel_Phi_3_Model = None

# API Configuration
API_KEY = os.getenv("API_KEY_REQUIRED_IF_EXECUTING_OUTSIDE_NGC", "")
if not API_KEY:
    logger.warning("API_KEY not set. OCR functionality may be limited.")

# Initialize OCR models if available
vlm = None
phi_vlm = None

if API_KEY and VisionLanguageModel:
    try:
        vlm = VisionLanguageModel(API_KEY, "https://ai.api.nvidia.com/v1/vlm/microsoft/florence-2")
        logger.info("Florence-2 model initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize Florence-2: {e}")

if API_KEY and TextExtractionModel_Phi_3_Model:
    try:
        phi_vlm = TextExtractionModel_Phi_3_Model(API_KEY, "https://integrate.api.nvidia.com/v1/chat/completions")
        logger.info("Phi-3.5 model initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize Phi-3.5: {e}")

def enhance_plate_image(image):
    """
    Enhance license plate image for better OCR results
    """
    try:
        if isinstance(image, np.ndarray):
            # Convert from BGR to RGB if needed
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(image)
        
        # Apply enhancements
        enhancer = ImageEnhance.Brightness(image)
        image = enhancer.enhance(1.3)
        
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(1.5)
        
        enhancer = ImageEnhance.Sharpness(image)
        image = enhancer.enhance(2.0)
        
        # Convert to grayscale for better text detection
        if image.mode == 'RGB':
            image = image.convert('L')
        
        return image
    except Exception as e:
        logger.error(f"Error enhancing image: {e}")
        return image

def extract_text_ocr(image_path, method='auto'):
    """
    Extract text from license plate using OCR
    Methods: 'florence', 'phi', 'auto'
    """
    if not os.path.exists(image_path):
        logger.error(f"Image not found: {image_path}")
        return None
    
    try:
        # Try Florence-2 first if available
        if method in ['auto', 'florence'] and vlm:
            logger.info("Attempting OCR with Florence-2")
            result = vlm.process_task(image_path, "output", 13)  # Task 13 = OCR
            if result and isinstance(result, dict) and result.get("extracted_data"):
                extracted = result["extracted_data"]
                if extracted and extracted != "N/A":
                    logger.info(f"Florence-2 extracted: {extracted}")
                    return extracted
        
        # Fallback to Phi-3.5
        if method in ['auto', 'phi'] and phi_vlm:
            logger.info("Attempting OCR with Phi-3.5")
            result = phi_vlm.phi_3_inference(image_path)
            if result and isinstance(result, dict) and result.get("extracted_data"):
                extracted = result["extracted_data"]
                if extracted and extracted != "N/A":
                    logger.info(f"Phi-3.5 extracted: {extracted}")
                    return extracted
        
        # If all methods fail
        logger.warning("All OCR methods failed to extract text")
        return None
        
    except Exception as e:
        logger.error(f"OCR extraction error: {e}")
        return None

def run_inference(image_path, output_dir, task_id):
    """
    Main inference function
    """
    try:
        # First try Florence-2
        if vlm:
            output_result = vlm.process_task(image_path, output_dir, task_id)
            
            if output_result and isinstance(output_result, dict) and output_result.get("extracted_data"):
                return output_result
        
        # Fallback to Phi-3.5
        if phi_vlm:
            output_result = phi_vlm.phi_3_inference(image_path)
            if output_result and isinstance(output_result, dict) and output_result.get("extracted_data"):
                return output_result
        
        # If both fail, return empty result
        return {"extracted_data": None, "error": "OCR failed"}
        
    except Exception as e:
        logger.error(f"Inference error: {e}")
        return {"extracted_data": None, "error": str(e)}

def preprocess_image_for_detection(image_path):
    """
    Preprocess image before sending to OCR
    """
    try:
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # Apply adaptive thresholding
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY_INV, 11, 2)
        
        # Denoise
        denoised = cv2.medianBlur(thresh, 3)
        
        # Save preprocessed image
        preprocessed_path = image_path.replace('.png', '_preprocessed.png')
        cv2.imwrite(preprocessed_path, denoised)
        
        return preprocessed_path
        
    except Exception as e:
        logger.error(f"Preprocessing error: {e}")
        return image_path

def validate_license_plate(text):
    """
    Validate and clean license plate text
    """
    if not text:
        return None
    
    # Remove special characters and extra spaces
    import re
    text = re.sub(r'[^\w\s]', '', text)
    text = ' '.join(text.split())
    
    # Common license plate patterns (adjust based on your region)
    patterns = [
        r'^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}$',  # Indian format
        r'^[A-Z]{1,3}[0-9]{1,4}[A-Z]{1,3}$',      # General format
        r'^[0-9]{4}[A-Z]{1,3}$',                   # Alternative format
    ]
    
    for pattern in patterns:
        if re.match(pattern, text):
            return text.upper()
    
    # If no pattern matches, return cleaned text
    return text.upper() if len(text) > 3 else None

# For backward compatibility with existing code
def process_image(image_path):
    """
    Legacy function for processing single image
    """
    result = run_inference(image_path, "output", 13)
    if result and "extracted_data" in result:
        return result["extracted_data"]
    return None
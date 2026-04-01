import os
import base64
import requests
import json
import logging
from PIL import Image
import io

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TextExtractionModel_Phi_3_Model:
    def __init__(self, api_key, base_url):
        self.api_key = api_key
        self.base_url = base_url
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json"
        }

    def preprocess_image(self, image_path, max_size=1024):
        """
        Preprocess and compress image for API
        """
        try:
            with Image.open(image_path) as img:
                # Convert to RGB if necessary
                if img.mode not in ('RGB', 'L'):
                    img = img.convert('RGB')
                
                # Resize if too large
                if max(img.size) > max_size:
                    ratio = max_size / max(img.size)
                    new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
                    img = img.resize(new_size, Image.Resampling.LANCZOS)
                
                # Save to bytes
                img_bytes = io.BytesIO()
                img.save(img_bytes, format='JPEG', quality=85)
                return img_bytes.getvalue()
                
        except Exception as e:
            logger.error(f"Image preprocessing error: {e}")
            return None

    def phi_3_inference(self, image_path):
        """
        Extract text from image using Phi-3.5 Vision model
        """
        try:
            # Check if file exists
            if not os.path.exists(image_path):
                logger.error(f"Image file not found: {image_path}")
                return {"error": "File not found", "extracted_data": None}
            
            # Preprocess image
            image_data = self.preprocess_image(image_path)
            if not image_data:
                return {"error": "Failed to process image", "extracted_data": None}
            
            # Encode image to base64
            image_b64 = base64.b64encode(image_data).decode()
            
            # Prepare payload with optimized prompt
            payload = {
                "model": 'microsoft/phi-3.5-vision-instruct',
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a license plate recognition system. Extract only the license plate text exactly as it appears."
                    },
                    {
                        "role": "user",
                        "content": f'Extract only the license plate number from this image. Return only the alphanumeric characters without any additional text or formatting.<img src="data:image/jpeg;base64,{image_b64}" />'
                    }
                ],
                "max_tokens": 50,  # Reduced for license plates
                "temperature": 0.1,  # Lower temperature for more consistent results
                "top_p": 0.7,
                "stream": False
            }
            
            # Send request
            response = requests.post(self.base_url, headers=self.headers, json=payload, timeout=30)
            
            # Check response
            if response.status_code != 200:
                logger.error(f"API request failed with status {response.status_code}: {response.text}")
                return {"error": f"API error: {response.status_code}", "extracted_data": None}
            
            # Parse response
            response_json = response.json()
            
            # Extract text from different possible response formats
            extracted_text = None
            if "choices" in response_json and len(response_json["choices"]) > 0:
                message = response_json["choices"][0].get("message", {})
                extracted_text = message.get("content", "")
                
                # Remove any special tokens
                if extracted_text:
                    extracted_text = extracted_text.replace('<s>', '').replace('</s>', '').strip()
                    
                    # Clean up the text
                    import re
                    # Keep only alphanumeric characters and common license plate symbols
                    extracted_text = re.sub(r'[^\w\s-]', '', extracted_text)
                    extracted_text = ' '.join(extracted_text.split())
            
            if extracted_text:
                logger.info(f"Extracted text: {extracted_text}")
                return {"extracted_data": extracted_text}
            else:
                logger.warning("No text extracted from response")
                return {"error": "No text extracted", "extracted_data": None}
                
        except requests.exceptions.Timeout:
            logger.error("Request timeout")
            return {"error": "Request timeout", "extracted_data": None}
        except requests.exceptions.RequestException as e:
            logger.error(f"Request failed: {e}")
            return {"error": str(e), "extracted_data": None}
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return {"error": str(e), "extracted_data": None}
    
    def batch_inference(self, image_paths):
        """
        Process multiple images in batch
        """
        results = []
        for image_path in image_paths:
            result = self.phi_3_inference(image_path)
            results.append({
                "image": image_path,
                "result": result
            })
        return results
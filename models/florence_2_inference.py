import os
import sys
import zipfile
import io
import requests
import json
import base64
import logging
from PIL import Image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VisionLanguageModel:
    def __init__(self, api_key, base_url):
        self.api_key = api_key
        self.base_url = base_url
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json"
        }
        self.prompts = [
            "<CAPTION>",
            "<DETAILED_CAPTION>",
            "<MORE_DETAILED_CAPTION>",
            "<OD>",
            "<DENSE_REGION_CAPTION>",
            "<REGION_PROPOSAL>",
            "<CAPTION_TO_PHRASE_GROUNDING>",
            "<REFERRING_EXPRESSION_SEGMENTATION>",
            "<REGION_TO_SEGMENTATION>",
            "<OPEN_VOCABULARY_DETECTION>",
            "<REGION_TO_CATEGORY>",
            "<REGION_TO_DESCRIPTION>",
            "<OCR>",
            "<OCR_WITH_REGION>"
        ]

    def upload_asset(self, file_path, description):
        """
        Uploads an asset to the NVCF API and returns the asset ID.
        """
        try:
            # Read and compress image if needed
            with open(file_path, "rb") as image_file:
                # Get file size
                file_size = os.path.getsize(file_path)
                
                # Compress if file is too large (> 5MB)
                if file_size > 5 * 1024 * 1024:
                    img = Image.open(file_path)
                    # Resize if too large
                    max_size = 1024
                    if max(img.size) > max_size:
                        ratio = max_size / max(img.size)
                        new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
                        img = img.resize(new_size, Image.Resampling.LANCZOS)
                    
                    # Save to bytes
                    img_bytes = io.BytesIO()
                    img.save(img_bytes, format='JPEG', quality=85)
                    image_data = img_bytes.getvalue()
                else:
                    image_data = image_file.read()
                
                # Request upload URL
                authorize = requests.post(
                    "https://api.nvcf.nvidia.com/v2/nvcf/assets",
                    headers={
                        "Authorization": self.headers["Authorization"],
                        "Content-Type": "application/json",
                        "Accept": "application/json"
                    },
                    json={"contentType": "image/jpeg", "description": description},
                    timeout=30
                )
                authorize.raise_for_status()
                
                # Upload to the provided URL
                response = requests.put(
                    authorize.json()["uploadUrl"],
                    data=image_data,
                    headers={
                        "x-amz-meta-nvcf-asset-description": description,
                        "content-type": "image/jpeg",
                    },
                    timeout=300
                )
                response.raise_for_status()
                return authorize.json()["assetId"]
                
        except Exception as e:
            logger.error(f"Asset upload error: {e}")
            raise

    def generate_content(self, task_id, asset_id):
        """
        Generates the content string for the API request.
        """
        if task_id < 0 or task_id >= len(self.prompts):
            raise ValueError(f"task_id should be within [0, {len(self.prompts)-1}]")
        
        prompt = self.prompts[task_id]
        return f'{prompt}<img src="data:image/jpeg;asset_id,{asset_id}" />'
    
    def extract_labels_from_response(self, extracted_data):
        """
        Extracts labels from the extracted JSON data.
        """
        labels = []
        
        try:
            for file_name, content in extracted_data.items():
                if file_name.endswith('.response'):
                    data = json.loads(content)
                    
                    if 'choices' in data and len(data['choices']) > 0:
                        message = data['choices'][0].get('message', {})
                        
                        # Try different response formats
                        if 'content' in message:
                            text = message['content']
                            labels.append(text.strip())
                        elif 'entities' in message:
                            entities = message.get('entities', {})
                            raw_labels = entities.get('labels', [])
                            clean_labels = [label.replace('</s>', '').strip() for label in raw_labels]
                            labels.extend(clean_labels)
                        else:
                            # Try to extract from response directly
                            response_text = str(message)
                            if response_text and response_text != '{}':
                                labels.append(response_text.strip())
                            
        except Exception as e:
            logger.error(f"Error extracting labels: {e}")
            
        return labels if labels else None

    def extract_from_response_content(self, content):
        """
        Extracts files directly from the response content (zip format).
        """
        extracted_data = {}
        
        try:
            # Try to parse as JSON first
            try:
                json_data = json.loads(content)
                extracted_data['response.json'] = json.dumps(json_data)
                return extracted_data
            except:
                pass
            
            # Try as ZIP
            try:
                with zipfile.ZipFile(io.BytesIO(content), 'r') as zip_ref:
                    for file_name in zip_ref.namelist():
                        try:
                            with zip_ref.open(file_name) as file:
                                file_content = file.read()
                                # Try to decode as text
                                try:
                                    decoded_content = file_content.decode('utf-8')
                                except:
                                    decoded_content = base64.b64encode(file_content).decode()
                                extracted_data[file_name] = decoded_content
                        except Exception as e:
                            logger.error(f"Error reading file {file_name}: {e}")
            except zipfile.BadZipFile:
                # Not a zip file, treat as plain text
                try:
                    decoded_content = content.decode('utf-8')
                    extracted_data['response.txt'] = decoded_content
                except:
                    extracted_data['response.bin'] = base64.b64encode(content).decode()
                    
        except Exception as e:
            logger.error(f"Error extracting from response: {e}")
            
        return extracted_data

    def process_task(self, image_path, output_dir, task_id):
        """
        Processes the task: uploads the image, generates content, and sends the API request.
        """
        try:
            # Check if file exists
            if not os.path.exists(image_path):
                logger.error(f"Image not found: {image_path}")
                return {"error": "Image not found", "extracted_data": None}
            
            # Upload the asset
            asset_id = self.upload_asset(image_path, "License Plate Image")
            
            # Generate the content
            content = self.generate_content(task_id, asset_id)
            
            # Prepare the API request payload
            inputs = {
                "messages": [{
                    "role": "user",
                    "content": content
                }],
                "max_tokens": 512,
                "temperature": 0.1
            }
            
            # Add asset references to headers
            headers = self.headers.copy()
            headers.update({
                "NVCF-INPUT-ASSET-REFERENCES": asset_id,
                "NVCF-FUNCTION-ASSET-IDS": asset_id
            })
            
            # Send the request
            response = requests.post(self.base_url, headers=headers, json=inputs, timeout=60)
            
            if response.status_code != 200:
                logger.error(f"API request failed: {response.status_code}")
                return {"error": f"API error: {response.status_code}", "extracted_data": None}
            
            # Extract data from response
            extracted_data = self.extract_from_response_content(response.content)
            final_result = self.extract_labels_from_response(extracted_data)
            
            if final_result:
                # Clean up the result
                result_text = ' '.join(final_result)
                # Remove special tokens
                result_text = result_text.replace('<s>', '').replace('</s>', '').strip()
                return {"extracted_data": result_text}
            else:
                return {"extracted_data": None, "error": "No text extracted"}
                
        except requests.exceptions.Timeout:
            logger.error("Request timeout")
            return {"error": "Request timeout", "extracted_data": None}
        except Exception as e:
            logger.error(f"Process task error: {e}")
            return {"error": str(e), "extracted_data": None}
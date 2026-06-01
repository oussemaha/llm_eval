from concurrent.futures import ThreadPoolExecutor
from src.preprocessing.MineruClient import MineruClient
from src.AI.Agent import Agent
from src.AI.STT import AudioProcessor
import tempfile
import soundfile as sf
from pathlib import Path
from PIL import Image
from typing import Union
from io import BytesIO
import base64
import librosa
import logging
import fitz  # PyMuPDF
import time

logger = logging.getLogger(__name__)
class Preprocessor:

    def __init__(self):
        self.mineru_client = MineruClient()
        self.tableAgent=Agent(system_prompt_file="assests/system_prompts/table_sys_prompt.md")
        self.chartAgent=Agent(system_prompt_file="assests/system_prompts/charts_sys_prompt.md")
        self.otherAgent=Agent(system_prompt_file="assests/system_prompts/other_sys_prompt.md")
        self.audio_processor=AudioProcessor()

    def _encode_image_and_grayscale(self, image: Union[str, Image.Image]) -> str:
        """
        Encode an image to base64 string.
        
        Args:
            image: File path or PIL Image
            
        Returns:
            Base64 encoded image string with data URL prefix
        """
        if isinstance(image, str):
            # Load image from path
            img = Image.open(image)
        elif isinstance(image, Image.Image):
            img = image
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")
        
        img = img.convert('L')  # Convert to grayscale
        # Convert to bytes
        buffered = BytesIO()
        img.save(buffered, format="JPEG")
        img_bytes = buffered.getvalue()
        
        # Encode to base64
        img_base64 = base64.b64encode(img_bytes).decode('utf-8')
        return f"data:image/jpeg;base64,{img_base64}"
    def _open_file_as_image(self, file_path):
        """
        Opens a file (PDF, TIFF, or image) and returns it as a list of PIL Images.
        Uses different methods for PDF/TIFF vs image files.
    
        Args:
            file_path (str or Path): Path to the file
    
        Returns:
            list: List of PIL.Image.Image objects
            None: If the file can't be opened
        """
        file_path = Path(file_path)
    
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
    
        # Handle PDF files
        if file_path.suffix.lower() == '.pdf':
            try:
                doc = fitz.open(file_path)
                images = []
                
                for page_num in range(len(doc)):
                    page = doc.load_page(page_num)
                    pix = page.get_pixmap()
                    
                    # Convert to PIL Image
                    img_bytes = pix.tobytes("png")
                    img = Image.open(BytesIO(img_bytes))
                    
                    images.append(img)
                
                doc.close()
                return images
    
            except Exception as e:
                print(f"Error reading PDF {file_path}: {str(e)}")
                return None
        
        # Handle TIFF files
        elif file_path.suffix.lower() in ['.tiff', '.tif']:
            try:
                images = []
                pil_img = Image.open(file_path)
                page_num = 0
                
                while True:
                    # Convert current page to RGB if needed
                    if pil_img.mode not in ('RGB', 'RGBA'):
                        img = pil_img.convert('RGB')
                    else:
                        img = pil_img.copy()
                    
                    images.append(img)
                    page_num += 1
                    
                    try:
                        pil_img.seek(page_num)
                    except EOFError:
                        break
                        
                return images
                    
            except Exception as e:
                print(f"Error reading TIFF {file_path}: {str(e)}")
                return None
                
        elif file_path.suffix.lower() == '.gif':
            try:
                images = []
                pil_img = Image.open(file_path)
                
                # Read first frame
                if pil_img.mode not in ('RGB', 'RGBA'):
                    img = pil_img.convert('RGB')
                else:
                    img = pil_img.copy()
                    
                images.append(img)
                return images
    
            except Exception as e:
                print(f"Error reading GIF {file_path}: {str(e)}")
                return None
        
        # Handle single image files
        else:
            try:
                # Use PIL to open the image
                img = Image.open(file_path)
                
                # Convert to RGB if needed
                if img.mode not in ('RGB', 'RGBA'):
                    img = img.convert('RGB')
                
                return [img]  # Return as list with single image
    
            except Exception as e:
                print(f"Error reading image {file_path}: {str(e)}")
                return None
    def process_file(self, i):
        additions = []
        if i.get("type") == "text":
            txt = i.get("text", "")
            try:
                pattern = re.compile(r"<table.*?>.*?</table>", re.DOTALL | re.IGNORECASE)
                tables = pattern.findall(txt)
            except Exception:
                tables = []

            if tables:
                t = time.time()

                def process_table_text(table_text: str) -> dict:
                    message = [{"role": "user", "content": [{"type": "text", "text": table_text}]}]
                    t = time.time()
                    result = self.tableAgent.run(history=message)
                    logger.info(f"Table agent processing time: {time.time() - t} seconds")
                    return {"type": "text", "text": f"{table_text} The description of the table is {result}"}

                # Preserve non-table text segments as separate entries and process each table in order.
                last_end = 0
                matches = list(re.finditer(r"<table.*?>.*?</table>", txt, re.DOTALL | re.IGNORECASE))
                table_texts = [match.group(0) for match in matches]

                with ThreadPoolExecutor(max_workers=min(10, len(table_texts))) as executor:
                    processed_tables = list(executor.map(process_table_text, table_texts))

                for match, processed_table in zip(matches, processed_tables):
                    if match.start() > last_end:
                        segment_text = txt[last_end:match.start()]
                        if segment_text.strip():
                            additions.append({"type": "text", "text": segment_text})
                    additions.append(processed_table)
                    last_end = match.end()

                if last_end < len(txt):
                    tail_text = txt[last_end:]
                    if tail_text.strip():
                        additions.append({"type": "text", "text": tail_text})

                logger.info(f"Table agent processing time: {time.time() - t} seconds")
            else:
                additions.append(i)
            return additions
        elif i.get("type") == "image_url":
            img_type = i["image_url"].get("type")
            url = i["image_url"]["url"]
            message = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]
            # Route to the correct agent
            if img_type == "table":
                t=time.time()
                result = self.tableAgent.run(history=message)
                logger.info(f"Table agent processing time: {time.time() - t} seconds")
            elif img_type == "chart":
                t=time.time()
                result = self.chartAgent.run(history=message)
                logger.info(f"Chart agent processing time: {time.time() - t} seconds")
            else:
                t=time.time()
                result = self.otherAgent.run(history=message)
                logger.info(f"Other agent processing time: {time.time() - t} seconds")
            additions.append({"type": "text", "text": f"{result}"})
        else:
            additions.append(i)
        return additions

    
    def preprocess_docs(self,docs:list[str])->list[dict]:
        t=time.time()
        files_content=self.mineru_client.parse_file(files_list=docs,backend="hybrid-http-client", server_url="http://localhost:30000",table_enable=True)
        logger.info(f"Mineru processing time for {len(docs)} documents: {time.time() - t} seconds")
        orig_image = []
        for image in docs:
            pil_images=self._open_file_as_image(image)
            if not pil_images:
                continue
            for img in pil_images:
                image_url = self._encode_image_and_grayscale(img)
                orig_image.append({
                    "type": "image_url",
                    "image_url": {
                        "url": image_url
                    }
                }) 
        docs_processed = []

        with ThreadPoolExecutor(max_workers=10) as executor:
            results = list(executor.map(self.process_file, files_content))

        for sublist in results:
            docs_processed.extend(sublist)
        if len(orig_image)>0:
            docs_processed.append({"type":"text","text":"the following are the original documents the truth, use them if needed, and verify the pervious extracted text is correct if not base only on the document"})
            docs_processed.extend(orig_image)
        
        return docs_processed
    def preprocess_audio(self,audio_path:str):
        content=[]
        result=""
        """
        if audio_path:
            # Handle Gradio audio format (tuple of sample_rate, audio_data or file path)
            audio_file = None
            if isinstance(audio_path, tuple):
                # Gradio returns (sample_rate, numpy_array)
                sample_rate, audio_data = audio_path
                # Save to temporary file
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    sf.write(tmp.name, audio_data, sample_rate)
                    audio_file = tmp.name
            else:
                # Direct file path
                audio_file = audio_path
            """
        if audio_path:
            audio_file = None

            # 1. Standardize the data to mono 16kHz
            if isinstance(audio_path, tuple):
                # Gradio (sr, numpy)
                sr_orig, data = audio_path
                # Convert to mono if stereo
                if len(data.shape) > 1:
                    data = librosa.to_mono(data.T)
                # Resample to 16kHz (Parakeet requirement)
                data = librosa.resample(data, orig_sr=sr_orig, target_sr=16000)
                sample_rate = 16000
            else:
                # It's a file path - we MUST load and force mono
                data, sample_rate = librosa.load(audio_path, sr=16000, mono=True)

            # 2. Save the cleaned mono audio to a temporary file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                sf.write(tmp.name, data, sample_rate)
                audio_file = tmp.name
            if audio_file:
                try:
                    audio_text = self.audio_processor.speech_to_text(audio_file)
                    content.append(
                        {"type": "text", "text": f"Audio transcription: {audio_text}"}
                    )
                    result=audio_text
                except Exception as e:
                    logger.error(f"Audio processing error: {e}")
                    content.append(
                        {
                            "type": "text",
                            "text": f"[Audio transcription failed: {str(e)}]",
                        }
                    )
                    result=f"failed to:{str(e)}"
        return result
    
import mimetypes
import re
import tempfile


def save_base64_image_to_temp(base64_str: str) -> str:
    """Decodes a base64 image string (with data URI prefix) and saves it

    to a temporary file with the correct file extension.

    Args:
        base64_str: The base64 string (e.g., "data:image/jpeg;base64,...")

    Returns:
        The absolute file path to the created temporary file.
    """
    # 1. Parse the data URI using regex to separate metadata from the raw base64 data
    # Format matches: data:[mime_type];base64,[data]
    match = re.match(r"^data:([^;]+);base64,(.+)$", base64_str)

    if match:
        mime_type = match.group(1)  # e.g., "image/jpeg"
        image_data_str = match.group(2)
        # Look up the extension matching the mime type (e.g., ".jpg")
        extension = mimetypes.guess_extension(mime_type) or ".tmp"
    else:
        # Fallback if the string doesn't include the data URI prefix
        image_data_str = base64_str
        extension = ".tmp"

    # 2. Decode the base64 string back into raw bytes
    image_bytes = base64.b64decode(image_data_str)

    # 3. Create a named temporary file that persists after closing
    # delete=False prevents the file from vanishing immediately so you can use it elsewhere
    with tempfile.NamedTemporaryFile(suffix=extension, delete=False) as temp_file:
        temp_file.write(image_bytes)
        temp_path = temp_file.name

    return temp_path
if __name__ == "__main__":
    pre=Preprocessor()
    response=pre.preprocess_docs(["/home/oussema/Downloads/Downloads/pdf_test/1.pdf"])
    with open("example.txt", "w", encoding="utf-8") as file:
        file.write(str(response))

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from database import get_database
from PIL import Image, UnidentifiedImageError
import pytesseract
import io
import os
from datetime import datetime
from bson import ObjectId
import json
import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise Exception("OPENROUTER_API_KEY not found in .env")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL_NAME = "openai/gpt-4.1-nano"  # Use gpt-4.1-nano via OpenRouter

app = FastAPI()

db = get_database()
file_metadata_col = db["file_metadata"]
ocr_col = db["ocr"]
invoice_col = db["invoice_data"]

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


async def extract_invoice_data_llm(text: str) -> dict:
    """
    Extract invoice data using OpenRouter LLM.
    Assumes the LLM returns strictly valid JSON.
    """
    prompt = f"""
    Extract the following fields from the text below strictly as JSON:
    - invoice number
    - invoice date
    - invoice amount
    - invoice tax percentage
    - seller name
    - buyer name

    Text:
    {text}
    """

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "You are a precise invoice data extractor."},
            {"role": "user", "content": prompt}
        ]
    }

    response = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=60)
    response.raise_for_status()
    result = response.json()
    content = result["choices"][0]["message"]["content"]

    # Directly convert LLM string response to Python dict
    return json.loads(content)


@app.post("/ocr")
async def ocr_endpoint(file: UploadFile = File(...)):
    try:
        if not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Only image files are allowed")

        filename = file.filename

        # Save file
        file_bytes = await file.read()
        timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S")
        saved_filepath = os.path.join(UPLOAD_DIR, f"{timestamp}_{filename}")
        with open(saved_filepath, "wb") as f:
            f.write(file_bytes)

        # Store file metadata
        file_meta = {
            "filename": filename,
            "filepath": saved_filepath,
            "uploaded_at": datetime.utcnow()
        }
        insert_result = await file_metadata_col.insert_one(file_meta)
        file_id = insert_result.inserted_id

        # Perform OCR
        try:
            image = Image.open(io.BytesIO(file_bytes))
        except UnidentifiedImageError:
            raise HTTPException(status_code=400, detail="Invalid image format")

        plain_text = pytesseract.image_to_string(image).strip()

        # Store word-level OCR
        ocr_data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
        words = []
        for i in range(len(ocr_data['level'])):
            text_word = ocr_data['text'][i].strip()
            if text_word and ocr_data['conf'][i] != "-1":
                words.append({
                    "text": text_word,
                    "left": ocr_data['left'][i],
                    "top": ocr_data['top'][i],
                    "width": ocr_data['width'][i],
                    "height": ocr_data['height'][i],
                    "conf": ocr_data['conf'][i]
                })
        await ocr_col.insert_one({"file_id": file_id, "words": words})

        # Extract structured invoice data using LLM
        invoice_data = await extract_invoice_data_llm(plain_text)

        # Save invoice data
        await invoice_col.insert_one({
            "file_id": file_id,
            "invoice_data": invoice_data,
            "created_at": datetime.utcnow()
        })

        return {
            "message": "OCR and LLM (OpenRouter) invoice extraction completed successfully",
            "file_id": str(file_id),
            "invoice_data": invoice_data
        }

    except HTTPException as he:
        raise he
    except Exception as e:
        return JSONResponse(content={"message": "Processing failed", "error": str(e)}, status_code=500)


@app.get("/invoice/{file_id}")
async def get_invoice(file_id: str):
    if not ObjectId.is_valid(file_id):
        raise HTTPException(status_code=400, detail="Invalid file_id format")

    oid = ObjectId(file_id)
    doc = await invoice_col.find_one({"file_id": oid})
    if not doc:
        raise HTTPException(status_code=404, detail="Invoice data not found")

    return {"file_id": str(doc["file_id"]), "invoice_data": doc["invoice_data"]}

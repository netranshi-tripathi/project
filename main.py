import os
import tempfile
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from paddleocr import PaddleOCR
from PyPDF2 import PdfReader
from PIL import Image
import numpy as np
import requests

app = FastAPI(title="Marksheet Extraction API")

# Load PaddleOCR
ocr = PaddleOCR(use_angle_cls=True, lang='en')

# Helper: Extract images from PDF
def pdf_to_images(pdf_bytes):
    from pdf2image import convert_from_bytes
    return convert_from_bytes(pdf_bytes)

# Helper: Run OCR on image
def run_ocr(image):
    rgb_image = image.convert("RGB")
    np_image = np.array(rgb_image)
    result = ocr.ocr(np_image)
    lines = []
    if result and result[0]:
        for line in result[0]:
            if isinstance(line[1], (list, tuple)) and len(line[1]) >= 2:
                text = line[1][0]
                conf = line[1][1]
            else:
                text = str(line[1])
                conf = None
            lines.append({'text': text, 'confidence': conf})
    return lines

# Helper: Call Hugging Face Inference API with OCR text
def extract_fields_with_llm(ocr_lines):
    # Prepare the prompt
    text = "\n".join([line['text'] for line in ocr_lines])
    prompt = (
        "Extract the following fields from this mark sheet text as JSON: "
        "Candidate details (Name, Father/Mother’s Name, Roll No, Registration No, DOB, Exam Year, Board/University, Institution), "
        "Subject-wise marks (subject, max marks/credits, obtained marks/credits, grade if present), "
        "Overall result/grade/division, Issue date/place (if present). "
        "Add a confidence score (0-1) for each field.\n\n"
        f"{text}"
    )
    # Call Hugging Face Inference API
    api_url = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.2"
    headers = {"Authorization": f"Bearer {os.getenv('HF_API_TOKEN')}"}
    response = requests.post(api_url, headers=headers, json={"inputs": prompt})
    if response.status_code == 200:
        try:
            # Try to extract JSON from the response
            import json
            output = response.json()
            # The output is usually a list of dicts with 'generated_text'
            generated = output[0]['generated_text'] if isinstance(output, list) else output.get('generated_text', '')
            json_start = generated.find('{')
            json_end = generated.rfind('}') + 1
            extracted_json = json.loads(generated[json_start:json_end])
            return extracted_json
        except Exception:
            return {"raw_output": response.text}
    else:
        return {"error": response.text}

@app.post("/extract")
async def extract_marksheet(file: UploadFile = File(...)):
    # Validate file type
    if file.content_type not in ["image/jpeg", "image/png", "application/pdf"]:
        raise HTTPException(status_code=400, detail="Invalid file type.")
    if hasattr(file, "size") and file.size and file.size > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large.")

    # Save file to temp
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    images = []
    if file.content_type == "application/pdf":
        with open(tmp_path, "rb") as f:
            pdf_bytes = f.read()
        images = pdf_to_images(pdf_bytes)
    else:
        images = [Image.open(tmp_path).convert("RGB")]

    os.unlink(tmp_path)

    # Process each image/page
    all_results = []
    for img in images:
        ocr_lines = run_ocr(img)
        extracted_fields = extract_fields_with_llm(ocr_lines)
        all_results.append({
            "ocr_lines": ocr_lines,
            "extracted_fields": extracted_fields
        })

    return JSONResponse(content={"pages": all_results})
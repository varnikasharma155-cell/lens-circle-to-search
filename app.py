from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import io
from PIL import Image
from pydantic import BaseModel
from main import search_product_text
from main import process_image_pipeline
from main import translate_text

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SearchQuery(BaseModel):
    query: str
    
class TranslateQuery(BaseModel):
    text: str
    target_language: str

@app.post("/analyze-image")
async def analyze_image(file: UploadFile = File(...)):
    
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents))
        
        max_size = (2000, 2000)
        img.thumbnail(max_size)
        
        formatted_output = process_image_pipeline(img)
        
        return JSONResponse(content=formatted_output)
    
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/search-text")
async def search_text(payload: SearchQuery):
    try:
        formatted_output = search_product_text(payload.query)
        return JSONResponse(content=formatted_output)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
 
    
@app.post("/translate")
async def translate(payload: TranslateQuery):
    try:
        translated = translate_text(payload.text, payload.target_language)
        if translated is None:
            return JSONResponse(status_code=500, content={"error": "Translation failed."})
        return JSONResponse(content={"translated_text": translated})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
      
#uvicorn app:app --reload
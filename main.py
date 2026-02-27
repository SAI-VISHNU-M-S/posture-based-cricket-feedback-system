import os
import shutil
import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Standard import for running directly via uvicorn
try:
    from shot_analyzer import analyze_cricket_shot
except ImportError:
    from .shot_analyzer import analyze_cricket_shot

app = FastAPI(title="Cricket Shot Analyzer API")

# --- 🛠️ THE FIX: CONFIGURING CORS ---
# This resolves the "Failed to Fetch" error by allowing the 
# browser to communicate with the server on Port 8001.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Mount the outputs folder so the frontend can stream the .mp4 files
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")

@app.get("/")
async def root():
    return {"message": "Cricket Shot Analyzer API is active"}

@app.post("/analyze")
async def analyze_video(video: UploadFile = File(...)):
    """
    Receives video (including .avi from UCF101), runs MediaPipe,
    and returns actionable technique feedback.
    """
    try:
        file_path = os.path.join(UPLOAD_DIR, video.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(video.file, buffer)
        
        # This calls the posture quality assessment logic
        result = analyze_cricket_shot(file_path)
        return result
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    # Standardizing to Port 8001 as seen in your terminal logs
    uvicorn.run(app, host="127.0.0.1", port=8001)
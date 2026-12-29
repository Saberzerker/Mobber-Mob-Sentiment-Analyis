import logging
import os
import sys
import tempfile
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.inference import get_pipeline

log = logging.getLogger("mobber")
EXTENSIONS = (".mp4", ".avi", ".mov", ".webm", ".mkv")
CHUNK = 1 << 20


@asynccontextmanager
async def lifespan(application: FastAPI):
    get_pipeline()
    yield


app = FastAPI(title="Mobber API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/analyze")
def analyze_video(file: UploadFile):  # plain def: runs in the threadpool
    name = file.filename or ""
    ext = os.path.splitext(name)[1].lower()
    if not name or ext not in EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported video format")

    limit = float(os.environ.get("MAX_UPLOAD_MB", "200")) * 1024 * 1024
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp_path = tmp.name
        try:
            size = 0
            while chunk := file.file.read(CHUNK):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(status_code=413, detail="Upload too large")
                tmp.write(chunk)
        except BaseException:
            tmp.close()
            os.unlink(tmp_path)
            raise
    try:
        return get_pipeline().process_video(tmp_path, fps=5)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        log.exception("analyze failed")
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        os.unlink(tmp_path)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port)

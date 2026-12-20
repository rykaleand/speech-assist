"""Local speech assistant. Run from the repository root."""
import os
import sqlite3
import subprocess
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parents[1]
STORE = Path(os.environ.get("SPEECH_ASSIST_STORE", ROOT / "results/app"))
STORE.mkdir(parents=True, exist_ok=True)
MODEL = Path(os.environ.get("SPEECH_ASSIST_MODEL", ROOT / "models/Qwen3-ASR-0.6B"))
app = FastAPI(docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
lock = threading.Lock()
model = None


def db():
    conn = sqlite3.connect(STORE / "samples.sqlite")
    conn.row_factory = sqlite3.Row
    return conn


with db() as conn:
    conn.execute("CREATE TABLE IF NOT EXISTS samples(id TEXT PRIMARY KEY, prediction TEXT, transcript TEXT)")


with db() as conn:
    conn.execute("""CREATE TABLE IF NOT EXISTS pronunciation_hints (
        sample_id TEXT NOT NULL, word TEXT NOT NULL, heard TEXT NOT NULL,
        PRIMARY KEY (sample_id, word)
    )""")


class PronunciationHint(BaseModel):
    word: str = Field(min_length=1, max_length=150)
    heard: str = Field(min_length=1, max_length=250)


@app.post("/api/samples/{key}/hints")
def save_hint(key: str, hint: PronunciationHint):
    sample(key)
    word, heard = hint.word.strip().lower(), hint.heard.strip()
    if not word or not heard:
        raise HTTPException(422, "Заполните слово и его звучание")
    with db() as conn:
        conn.execute("""INSERT INTO pronunciation_hints VALUES (?, ?, ?)
            ON CONFLICT(sample_id, word) DO UPDATE SET heard=excluded.heard""", (key, word, heard))
    return {"word": word, "heard": heard}


@app.middleware("http")
async def local_origin(request: Request, call_next):
    from fastapi.responses import JSONResponse
    if request.method == "POST" and request.headers.get("origin") not in (None, str(request.base_url).rstrip("/")):
        return JSONResponse({"detail": "Требуется локальная страница приложения"}, status_code=403)
    return await call_next(request)


@app.get("/")
def index():
    return FileResponse(ROOT / "docs/app/index.html")


@app.post("/api/samples")
async def upload(request: Request):
    key = uuid.uuid4().hex
    source = STORE / (key + ".upload")
    wav = STORE / (key + ".wav")
    try:
        size = 0
        with source.open("wb") as stream:
            async for chunk in request.stream():
                size += len(chunk)
                if size > 20 * 1024**2:
                    raise HTTPException(413, "Файл больше 20 МБ")
                stream.write(chunk)
        import asyncio
        run = await asyncio.to_thread(subprocess.run, [
            "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
            "-i", str(source), "-t", "121", "-vn", "-ar", "16000", "-ac", "1",
            "-c:a", "pcm_s16le", str(wav)], capture_output=True, timeout=60)
        if run.returncode:
            raise HTTPException(422, "Не удалось прочитать аудио")
        import wave
        with wave.open(str(wav)) as audio:
            if not 0 < audio.getnframes() <= 120 * 16000:
                raise HTTPException(422, "Нужна запись длительностью до двух минут")
        with db() as conn:
            conn.execute("INSERT INTO samples(id) VALUES (?)", (key,))
    except Exception:
        wav.unlink(missing_ok=True)
        raise
    finally:
        source.unlink(missing_ok=True)
    return {"id": key}


def sample(key):
    with db() as conn:
        row = conn.execute("SELECT * FROM samples WHERE id=?", (key,)).fetchone()
    if row is None:
        raise HTTPException(404, "Запись не найдена")
    return dict(row)


@app.get("/api/samples")
def library():
    with db() as conn:
        records = {row["id"]: dict(row, hints=[]) for row in conn.execute("SELECT * FROM samples ORDER BY rowid DESC")}
        for hint in conn.execute("SELECT * FROM pronunciation_hints ORDER BY word"):
            records[hint["sample_id"]]["hints"].append({"word": hint["word"], "heard": hint["heard"]})
        return list(records.values())


@app.get("/api/samples/{key}/audio")
def audio_file(key: str):
    sample(key)
    return FileResponse(STORE / (key + ".wav"), media_type="audio/wav")


@app.post("/api/samples/{key}/recognize")
def recognize(key: str):
    global model
    with lock:
        row = sample(key)
        if row["prediction"] is not None:
            return {"text": row["prediction"]}
        import torch
        from qwen_asr import Qwen3ASRModel
        if model is None:
            model = Qwen3ASRModel.from_pretrained(str(MODEL), dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                                                 device_map="cuda:0" if torch.cuda.is_available() else "cpu")
        text = model.transcribe(audio=str(STORE / (key + ".wav")), language="Russian")[0].text
        with db() as conn:
            conn.execute("UPDATE samples SET prediction=? WHERE id=?", (text,key))
    return {"text": text}


class Correction(BaseModel):
    text: str = Field(min_length=1, max_length=10000)


@app.post("/api/samples/{key}/confirm")
def confirm(key: str, correction: Correction):
    sample(key)
    text = correction.text.strip()
    if not text:
        raise HTTPException(422, "Введите транскрипцию")
    with db() as conn:
        conn.execute("UPDATE samples SET transcript=? WHERE id=?", (text,key))
    return {"text": text}


@app.get("/api/training.jsonl")
def training_data():
    import json
    from fastapi.responses import PlainTextResponse
    rows = reversed(library())
    return PlainTextResponse("".join(json.dumps({"audio": str((STORE / (r["id"]+".wav")).resolve()),
        "text": "language Russian<asr_text>"+r["transcript"]}, ensure_ascii=False)+"\n" for r in rows if r["transcript"]),
        headers={"Content-Disposition":"attachment; filename=training.jsonl"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8765)

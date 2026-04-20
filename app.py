"""
Qwen3-TTS Studio — FastAPI backend
Lightweight wrapper around the DashScope Qwen3-TTS REST API.

Render free plan compatible (< 512MB RAM) — no local model inference.
"""
import os
import base64
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="Qwen3-TTS Studio",
    description="Web UI for Qwen3-TTS via DashScope API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# ─────────────────────────────────────────────────────────────
# DashScope configuration
#   docs: https://help.aliyun.com/zh/model-studio/qwen-tts-api
# ─────────────────────────────────────────────────────────────
DASHSCOPE_REGION = os.getenv("DASHSCOPE_REGION", "intl").lower()
DASHSCOPE_HOSTS = {
    "intl":     "https://dashscope-intl.aliyuncs.com",
    "cn":       "https://dashscope.aliyuncs.com",
    "us":       "https://dashscope-us.aliyuncs.com",
    "hk":       "https://cn-hongkong.dashscope.aliyuncs.com",
}
DASHSCOPE_BASE = DASHSCOPE_HOSTS.get(DASHSCOPE_REGION, DASHSCOPE_HOSTS["intl"])
DASHSCOPE_TTS_URL = f"{DASHSCOPE_BASE}/api/v1/services/aigc/multimodal-generation/generation"

MODEL_CUSTOM_VOICE  = "qwen3-tts-flash"
MODEL_INSTRUCT_CV   = "qwen3-tts-instruct-flash"
MODEL_VOICE_DESIGN  = "qwen3-tts-vd-2026-01-26"
MODEL_VOICE_CLONE   = "qwen3-tts-vc-2026-01-22"

# ─────────────────────────────────────────────────────────────
# Official Qwen3-TTS speaker catalogue
# Source: https://github.com/QwenLM/Qwen3-TTS
#   9 premium timbres; each speaker can speak any supported language.
# ─────────────────────────────────────────────────────────────
SPEAKERS = [
    {"id": "Cherry",   "name": "Cherry",     "lang": "Chinese",  "gender": "female", "desc": "Warm young female, balanced and versatile."},
    {"id": "Ethan",    "name": "Ethan",      "lang": "Chinese",  "gender": "male",   "desc": "Friendly young male, natural conversational tone."},
    {"id": "Vivian",   "name": "Vivian",     "lang": "Chinese",  "gender": "female", "desc": "Bright, slightly edgy young female voice."},
    {"id": "Serena",   "name": "Serena",     "lang": "Chinese",  "gender": "female", "desc": "Warm, gentle young female voice."},
    {"id": "Uncle_Fu", "name": "Uncle Fu",   "lang": "Chinese",  "gender": "male",   "desc": "Seasoned male voice with low, mellow timbre."},
    {"id": "Dylan",    "name": "Dylan",      "lang": "Chinese",  "gender": "male",   "desc": "Youthful Beijing male, clear and natural timbre."},
    {"id": "Eric",     "name": "Eric",       "lang": "Chinese",  "gender": "male",   "desc": "Lively Chengdu male with husky brightness."},
    {"id": "Ryan",     "name": "Ryan",       "lang": "English",  "gender": "male",   "desc": "Dynamic American male with strong rhythmic drive."},
    {"id": "Aiden",    "name": "Aiden",      "lang": "English",  "gender": "male",   "desc": "Sunny American male with a clear midrange."},
    {"id": "Ono_Anna", "name": "Ono Anna",   "lang": "Japanese", "gender": "female", "desc": "Playful Japanese female, light and nimble."},
    {"id": "Sohee",    "name": "Sohee",      "lang": "Korean",   "gender": "female", "desc": "Warm Korean female with rich emotion."},
]

LANGUAGES = [
    "Auto", "Chinese", "English", "Japanese", "Korean",
    "German", "French", "Russian", "Portuguese", "Spanish", "Italian",
]

VOICE_DESIGN_EXAMPLES = [
    "Male, 30 years old, deep and authoritative voice, slightly slower pace",
    "Female, 25 years old, cheerful and energetic, fast speaking rate",
    "Old man, 70 years old, wise and calm voice, with gentle pauses",
    "Young girl, 10 years old, high-pitched, playful and curious",
    "News anchor, neutral accent, professional and clear enunciation",
    "Audiobook narrator, warm baritone, steady pacing, immersive",
    "Podcast host, friendly and conversational, subtle laugh in voice",
    "体现撒娇稚嫩的萝莉女声，音调偏高且起伏明显",
    "男性，35岁，成熟稳重，语速适中，带有一丝磁性的低沉音色",
]

INSTRUCT_PRESETS = [
    {"emoji": "😄", "label": "Happy",        "text": "Speak very happily and enthusiastically!"},
    {"emoji": "😌", "label": "Calm",         "text": "Speak in a calm, professional and slow manner."},
    {"emoji": "😢", "label": "Sad",          "text": "Speak in a sad and emotional tone."},
    {"emoji": "⚡", "label": "Excited",       "text": "Speak in an excited and energetic way, fast pace."},
    {"emoji": "💙", "label": "Carinhoso",    "text": "Fale com muito carinho e gentileza, pausando nos momentos certos."},
    {"emoji": "😠", "label": "愤怒",         "text": "用特别愤怒的语气说"},
    {"emoji": "🎭", "label": "Dramatic",     "text": "Speak with theatrical intensity, varying pitch and volume."},
    {"emoji": "🤫", "label": "Whisper",      "text": "Speak in a soft whispered voice, intimate and gentle."},
]

# ─────────────────────────────────────────────────────────────
# Pydantic models
# ─────────────────────────────────────────────────────────────
class CustomVoiceRequest(BaseModel):
    text: str
    language: str = "Auto"
    speaker: str = "Cherry"
    instruct: Optional[str] = None
    api_key: Optional[str] = None

class VoiceDesignRequest(BaseModel):
    text: str
    language: str = "Auto"
    instruct: str
    api_key: Optional[str] = None

# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def resolve_api_key(request_key: Optional[str] = None) -> str:
    key = (request_key or os.getenv("DASHSCOPE_API_KEY", "")).strip()
    if not key or key.startswith("sk-xxx"):
        raise HTTPException(
            status_code=401,
            detail=(
                "DashScope API Key not configured. "
                "Set it in the UI (gear icon) or define DASHSCOPE_API_KEY on the server. "
                "Get a free key at https://modelstudio.console.alibabacloud.com"
            ),
        )
    return key


async def call_dashscope(payload: dict, api_key: str) -> dict:
    """POST payload to DashScope and return parsed JSON."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            response = await client.post(DASHSCOPE_TTS_URL, headers=headers, json=payload)
        except httpx.RequestError as e:
            raise HTTPException(status_code=502, detail=f"Network error reaching DashScope: {e}")

    if response.status_code != 200:
        try:
            err = response.json()
            msg = err.get("message") or err.get("error", {}).get("message") or response.text
            code = err.get("code") or err.get("error", {}).get("code") or ""
            msg = f"[{code}] {msg}" if code else msg
        except Exception:
            msg = response.text[:400]
        raise HTTPException(status_code=response.status_code, detail=f"DashScope: {msg}")

    return response.json()


async def fetch_audio_bytes(url: str) -> bytes:
    async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
        r = await client.get(url)
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Failed to fetch audio from DashScope CDN ({r.status_code}).")
    return r.content


def extract_audio(data: dict) -> tuple[str, str]:
    """Return (audio_b64, source) where source is 'url' or 'data'."""
    output = data.get("output") or {}
    audio = output.get("audio") or {}
    if isinstance(audio, str):  # some responses inline base64 directly
        return audio, "data"
    if audio.get("data"):
        return audio["data"], "data"
    if audio.get("url"):
        return audio["url"], "url"
    raise HTTPException(status_code=502, detail=f"Unexpected DashScope response shape: {data}")


# ─────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    return FileResponse(str(static_dir / "index.html"))


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "Qwen3-TTS Studio",
        "region": DASHSCOPE_REGION,
        "endpoint": DASHSCOPE_TTS_URL,
    }


@app.get("/api/config")
async def get_config():
    return {
        "has_api_key": bool(os.getenv("DASHSCOPE_API_KEY", "")) and not os.getenv("DASHSCOPE_API_KEY", "").startswith("sk-xxx"),
        "region": DASHSCOPE_REGION,
        "models": {
            "custom_voice": MODEL_CUSTOM_VOICE,
            "instruct":     MODEL_INSTRUCT_CV,
            "voice_design": MODEL_VOICE_DESIGN,
            "voice_clone":  MODEL_VOICE_CLONE,
        },
    }


@app.get("/api/speakers")
async def get_speakers():
    return {"speakers": SPEAKERS}


@app.get("/api/languages")
async def get_languages():
    return {"languages": LANGUAGES}


@app.get("/api/voice-design-examples")
async def get_voice_design_examples():
    return {"examples": VOICE_DESIGN_EXAMPLES}


@app.get("/api/instruct-presets")
async def get_instruct_presets():
    return {"presets": INSTRUCT_PRESETS}


# ─── Custom Voice ───────────────────────────────────────────
@app.post("/api/tts/custom-voice")
async def tts_custom_voice(req: CustomVoiceRequest):
    api_key = resolve_api_key(req.api_key)
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    model = MODEL_INSTRUCT_CV if (req.instruct and req.instruct.strip()) else MODEL_CUSTOM_VOICE

    input_payload: dict = {
        "text": req.text,
        "voice": req.speaker,
        "language_type": req.language,
    }
    if req.instruct and req.instruct.strip():
        input_payload["instruct"] = req.instruct.strip()

    payload = {"model": model, "input": input_payload}
    data = await call_dashscope(payload, api_key)
    audio_value, source = extract_audio(data)

    if source == "url":
        audio_bytes = await fetch_audio_bytes(audio_value)
        audio_b64 = base64.b64encode(audio_bytes).decode()
    else:
        audio_b64 = audio_value

    return JSONResponse({
        "audio": audio_b64,
        "format": "wav",
        "sample_rate": 24000,
        "model": model,
        "speaker": req.speaker,
        "language": req.language,
        "usage": data.get("usage"),
    })


# ─── Voice Design ───────────────────────────────────────────
@app.post("/api/tts/voice-design")
async def tts_voice_design(req: VoiceDesignRequest):
    api_key = resolve_api_key(req.api_key)
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    if not req.instruct.strip():
        raise HTTPException(status_code=400, detail="Voice description is required.")

    payload = {
        "model": MODEL_VOICE_DESIGN,
        "input": {
            "text": req.text,
            "language_type": req.language,
            "instruct": req.instruct.strip(),
        },
    }
    data = await call_dashscope(payload, api_key)
    audio_value, source = extract_audio(data)
    if source == "url":
        audio_bytes = await fetch_audio_bytes(audio_value)
        audio_b64 = base64.b64encode(audio_bytes).decode()
    else:
        audio_b64 = audio_value

    return JSONResponse({
        "audio": audio_b64,
        "format": "wav",
        "sample_rate": 24000,
        "model": MODEL_VOICE_DESIGN,
        "language": req.language,
        "usage": data.get("usage"),
    })


# ─── Voice Clone ────────────────────────────────────────────
@app.post("/api/tts/voice-clone")
async def tts_voice_clone(
    text: str = Form(...),
    language: str = Form("Auto"),
    ref_text: str = Form(""),
    instruct: str = Form(""),
    api_key: str = Form(""),
    ref_audio: UploadFile = File(...),
):
    resolved_key = resolve_api_key(api_key or None)
    if not text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    ref_audio_bytes = await ref_audio.read()
    if len(ref_audio_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Reference audio must be ≤ 10MB.")
    if len(ref_audio_bytes) < 1000:
        raise HTTPException(status_code=400, detail="Reference audio is too small or unreadable.")

    ref_audio_b64 = base64.b64encode(ref_audio_bytes).decode()

    input_payload: dict = {
        "text": text,
        "language_type": language,
        "reference_audio": ref_audio_b64,
    }
    if ref_text.strip():
        input_payload["reference_text"] = ref_text.strip()
    if instruct.strip():
        input_payload["instruct"] = instruct.strip()

    payload = {"model": MODEL_VOICE_CLONE, "input": input_payload}
    data = await call_dashscope(payload, resolved_key)
    audio_value, source = extract_audio(data)
    if source == "url":
        audio_bytes = await fetch_audio_bytes(audio_value)
        audio_b64 = base64.b64encode(audio_bytes).decode()
    else:
        audio_b64 = audio_value

    return JSONResponse({
        "audio": audio_b64,
        "format": "wav",
        "sample_rate": 24000,
        "model": MODEL_VOICE_CLONE,
        "language": language,
        "usage": data.get("usage"),
    })


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)

import base64
import io
import edge_tts
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

app = FastAPI(title="Vocal Book Edge TTS Indonesia (Gratis)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Peta pembicara resmi Bahasa Indonesia (Microsoft Edge Neural)
VOICES = {
    "gadis": "id-ID-GadisNeural",   # Perempuan alami
    "ardi": "id-ID-ArdiNeural",     # Laki-laki alami
    "wibowo": "id-ID-ArdiNeural",   # Alias laki-laki
}

def rate_to_edge_str(rate: float) -> str:
    pct = int(round((max(0.5, min(2.0, float(rate))) - 1.0) * 100))
    return f"{pct:+d}%"

async def synthesize_mp3(text: str, speaker: str, rate: float) -> bytes:
    voice = VOICES.get((speaker or "gadis").lower().strip(), VOICES["gadis"])
    rate_str = rate_to_edge_str(rate)
    # Sedikit turunkan pitch untuk alias 'wibowo' agar lebih berwibawa
    pitch_str = "-6Hz" if (speaker or "").lower().strip() == "wibowo" else "+0Hz"
    communicate = edge_tts.Communicate(text=text.strip(), voice=voice, rate=rate_str, pitch=pitch_str)
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    audio = buf.getvalue()
    if not audio:
        raise RuntimeError("Audio kosong dari Edge TTS")
    return audio

class PredictBody(BaseModel):
    data: list

@app.get("/")
@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "Vocal Book Edge TTS Indonesia",
        "voices": ["gadis (Perempuan)", "ardi (Laki-laki)", "wibowo (Laki-laki dalam)"]
    }

@app.get("/tts")
async def tts_get(
    text: str = Query(..., min_length=1, max_length=2000),
    speaker: str = Query("gadis"),
    rate: float = Query(1.0, ge=0.5, le=2.0),
):
    try:
        mp3_bytes = await synthesize_mp3(text, speaker, rate)
        return Response(content=mp3_bytes, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/predict")
async def predict(body: PredictBody):
    """Kompatibel langsung dengan format fetchDratAudioUrl di Vocal Book."""
    if not body.data or not str(body.data[0]).strip():
        raise HTTPException(status_code=400, detail="Teks tidak boleh kosong")
    text = str(body.data[0]).strip()[:2000]
    speaker = str(body.data[1]).strip() if len(body.data) > 1 else "gadis"
    rate = float(body.data[2]) if len(body.data) > 2 else 1.0
    try:
        mp3_bytes = await synthesize_mp3(text, speaker, rate)
        b64 = base64.b64encode(mp3_bytes).decode("ascii")
        return {"data": [f"data:audio/mpeg;base64,{b64}"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

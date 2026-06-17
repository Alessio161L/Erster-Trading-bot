# app.py
import os
import io
import json
import base64
from typing import List, Optional

import requests
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from PIL import Image
from youtube_transcript_api import YouTubeTranscriptApi
from yt_dlp import YoutubeDL
from groq import Groq

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY fehlt.")

client = Groq(api_key=GROQ_API_KEY)
app = FastAPI(title="Trading Strategy AI")

DATA_DIR = "data"
STRATEGIES_FILE = os.path.join(DATA_DIR, "strategies.json")
os.makedirs(DATA_DIR, exist_ok=True)

if not os.path.exists(STRATEGIES_FILE):
    with open(STRATEGIES_FILE, "w", encoding="utf-8") as f:
        json.dump([], f, ensure_ascii=False, indent=2)


class VideoInput(BaseModel):
    url: str


class AnalyzeTextInput(BaseModel):
    chart_notes: str


def load_strategies():
    with open(STRATEGIES_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_strategies(strategies):
    with open(STRATEGIES_FILE, "w", encoding="utf-8") as f:
        json.dump(strategies, f, ensure_ascii=False, indent=2)


def extract_video_id(url: str) -> Optional[str]:
    if "youtu.be/" in url:
        return url.split("youtu.be/")[1].split("?")[0]
    if "youtube.com/watch?v=" in url:
        return url.split("v=")[1].split("&")[0]
    if "youtube.com/shorts/" in url:
        return url.split("youtube.com/shorts/")[1].split("?")[0]
    return None


def get_video_metadata(url: str):
    ydl_opts = {"quiet": True, "skip_download": True}
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        return {
            "title": info.get("title"),
            "channel": info.get("channel"),
            "description": info.get("description", ""),
            "webpage_url": info.get("webpage_url", url),
        }


def get_transcript_text(video_id: str) -> str:
    transcript = YouTubeTranscriptApi.get_transcript(video_id, languages=["de", "en"])
    return "\n".join([x["text"] for x in transcript])


def summarize_strategy_from_video(title: str, description: str, transcript: str, url: str):
    prompt = f"""
Du bist ein präziser Trading-Strategie-Analyst.

Analysiere das folgende YouTube-Video und extrahiere ausschließlich die Trading-Strategie dahinter.
Wichtig:
- Keine allgemeinen Floskeln.
- Erkenne konkrete Entry-Regeln, Exit-Regeln, Stop-Loss-Logik, Take-Profit-Logik, Marktstruktur, Indikatoren, Timeframes, Risk-Management.
- Wenn etwas unklar ist, markiere es als "unsicher".
- Liefere JSON.

Video-URL: {url}
Titel: {title}

Beschreibung:
{description[:6000]}

Transkript:
{transcript[:20000]}

JSON-Format:
{{
  "strategy_name": "...",
  "summary": "...",
  "market_type": ["forex", "crypto", "stocks", "indices"],
  "timeframes": ["..."],
  "indicators": ["..."],
  "entry_rules": ["..."],
  "exit_rules": ["..."],
  "stop_loss_rules": ["..."],
  "take_profit_rules": ["..."],
  "risk_management": ["..."],
  "confluence_factors": ["..."],
  "invalidations": ["..."],
  "notes": ["..."],
  "confidence": 0.0
}}
"""
    response = client.chat.completions.create(
        model="llama3-8b-8192",
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "Du extrahierst Trading-Strategien strukturiert und streng."},
            {"role": "user", "content": prompt},
        ],
    )
    return json.loads(response.choices[0].message.content)


def image_file_to_base64(upload_file: UploadFile) -> str:
    content = upload_file.file.read()
    try:
        img = Image.open(io.BytesIO(content))
        img.verify()
    except Exception:
        raise HTTPException(status_code=400, detail="Ungültige Bilddatei.")
    return base64.b64encode(content).decode("utf-8")


@app.get("/")
def root():
    return {"status": "ok"}


@app.post("/ingest-video")
def ingest_video(payload: VideoInput):
    video_id = extract_video_id(payload.url)
    if not video_id:
        raise HTTPException(status_code=400, detail="Ungültige YouTube-URL.")

    try:
        metadata = get_video_metadata(payload.url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fehler bei Metadaten: {str(e)}")

    try:
        transcript = get_transcript_text(video_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fehler beim Transkript: {str(e)}")

    try:
        strategy = summarize_strategy_from_video(
            metadata["title"],
            metadata["description"],
            transcript,
            metadata["webpage_url"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fehler bei Strategieanalyse: {str(e)}")

    strategies = load_strategies()
    record = {
        "video_url": metadata["webpage_url"],
        "video_title": metadata["title"],
        "channel": metadata["channel"],
        "strategy": strategy,
    }
    strategies.append(record)
    save_strategies(strategies)

    return {"message": "Strategie gespeichert.", "data": record}


@app.get("/strategies")
def list_strategies():
    return {"strategies": load_strategies()}


@app.post("/analyze-chart-image")
async def analyze_chart_image(
    image: UploadFile = File(...),
    extra_context: str = Form(default="")
):
    strategies = load_strategies()
    if not strategies:
        raise HTTPException(status_code=400, detail="Keine Strategien gespeichert.")

    image_b64 = image_file_to_base64(image)

    strategy_text = json.dumps(strategies, ensure_ascii=False, indent=2)[:50000]

    prompt = f"""
Du bist ein Trading-Chart-Analyst.

Du bekommst:
1. Eine Sammlung gespeicherter Strategien aus YouTube-Videos.
2. Ein Bild eines Trading-Charts.

Deine Aufgabe:
- Prüfe, ob der Chart Setups zeigt, die zu den gespeicherten Strategien passen.
- Erkenne die wahrscheinlichste passende Strategie.
- Erkläre warum.
- Nenne mögliche Entry-Zonen, Stop-Loss-Zonen, Take-Profit-Zonen, Invalidierung.
- Falls nichts passt, sage das klar.
- Keine Garantiebehauptungen.
- Antworte strukturiert auf Deutsch.

Gespeicherte Strategien:
{strategy_text}

Zusätzlicher Kontext vom Nutzer:
{extra_context}
"""

    response = client.chat.completions.create(
        model="llama3-8b-8192",
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": "Du analysierst Tradingcharts anhand gegebener Strategieregeln und bleibst präzise, vorsichtig und strukturiert."
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_b64}"
                        }
                    },
                ],
            },
        ],
    )

    return {"analysis": response.choices[0].message.content}


@app.post("/analyze-chart-text")
def analyze_chart_text(payload: AnalyzeTextInput):
    strategies = load_strategies()
    if not strategies:
        raise HTTPException(status_code=400, detail="Keine Strategien gespeichert.")

    strategy_text = json.dumps(strategies, ensure_ascii=False, indent=2)[:50000]

    prompt = f"""
Du bist ein Trading-Analyst.

Vergleiche die folgende Chart-Beschreibung mit den gespeicherten Strategien und gib die beste Übereinstimmung zurück.

Gespeicherte Strategien:
{strategy_text}

Chart-Beschreibung:
{payload.chart_notes}

Antworte auf Deutsch und strukturiert mit:
- Passende Strategie
- Begründung
- Möglicher Entry
- Möglicher Stop Loss
- Möglicher Take Profit
- Invalidierung
- Risiko-Hinweis
"""

    response = client.chat.completions.create(
        model="llama3-8b-8192",
        temperature=0.2,
        messages=[
            {"role": "system", "content": "Du vergleichst Trading-Setups mit Strategieregeln."},
            {"role": "user", "content": prompt},
        ],
    )

    return {"analysis": response.choices[0].message.content}

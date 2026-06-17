# Erster Trading Bot

Ein Trading-Strategie-Analyst und Chart-Auswerter basierend auf FastAPI und OpenAI.
Der Bot kann YouTube-Videos analysieren, Trading-Strategien extrahieren und Trading-Charts anhand dieser Strategien bewerten.

## Features
- Extrahieren von Trading-Strategien aus YouTube-Videos
- Speichern der Strategien in einer lokalen JSON-Datei
- Bild-basierte Chart-Analyse mit passenden Strategien
- Text-basierte Chart-Analyse

## Installation

```bash
pip install -r requirements.txt
```

## Starten

```bash
uvicorn app:app --reload
```

## Umgebungsvariablen
Es wird ein `OPENAI_API_KEY` benötigt.

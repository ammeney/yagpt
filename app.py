import os
import json
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

# Берем API-ключ и ID каталога из переменных окружения
YANDEX_API_KEY = os.getenv("YANDEX_API_KEY")
FOLDER_ID = os.getenv("YANDEX_FOLDER_ID")

YANDEX_API_URL = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"

app = FastAPI(title="NER with YandexGPT")

# Модели ввода/вывода
class PredictIn(BaseModel):
    input: str

class SpanOut(BaseModel):
    start_index: int
    end_index: int
    entity: str


def extract_json(text: str) -> str:
    """Очищает ответ модели от markdown-обрамления ` и возможного 'json'"""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.replace("json", "", 1).strip()
    return text


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/api/predict", response_model=List[SpanOut])
async def predict(payload: PredictIn) -> List[SpanOut]:
    text = payload.input.strip()
    if not text:
        return []

    prompt = """
  Ты разметчик текста поисковых запросов в мобильном приложении продуктового ритейла. Получаешь строку и возвращаешь список сущностей в формате JSON.

  Правила:
  - BIO-формат (B-XXX, I-XXX), если слово не является частью сущности, то ставь O, каждое слово запроса должно быть размечено.
  - entity — метка (один из 4: TYPE, BRAND, VOLUME, PERCENTAGE).
  - start_index совпадает с индексом начала слова а end_index  равен индексу конца слова + 1.
  - Формат ответа: [{"start_index": 0, "end_index": 4, "entity": "B-TYPE"},{"start_index": 5, "end_index": 9, "entity": "I-TYPE"}]. Никаких комментариев, только JSON, в JSON убери все лишние символы.

  Текст:""" + text

    headers = {
        "Authorization": f"Api-Key {YANDEX_API_KEY}",
        "x-folder-id": f"{FOLDER_ID}"
    }

    body = {
        "modelUri": f"gpt://{FOLDER_ID}/yandexgpt-lite/latest",
        "completionOptions": {
            "stream": False,
            "temperature": 0.6,
            "maxTokens": 2000
        },
        "messages": [
            {"role": "user", "text": prompt}
        ]
    }

    try:
        resp = requests.post(YANDEX_API_URL, headers=headers, json=body)
        resp.raise_for_status()
        result = resp.json()

        # Проверим на ошибку от API
        if "error" in result:
            raise HTTPException(status_code=500, detail=f"YandexGPT error: {result['error']}")

        raw_output = result["result"]["alternatives"][0]["message"]["text"]
        clean_output = extract_json(raw_output)

        spans = json.loads(clean_output)

        return [SpanOut(**s) for s in spans]

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

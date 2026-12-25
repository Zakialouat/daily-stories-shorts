import os
import re
import json
import time
import math
import asyncio
import logging
import hashlib
from pathlib import Path
from datetime import datetime, timedelta, timezone

import requests
import edge_tts
import numpy as np

from PIL import (
    Image,
    ImageDraw,
    ImageFont,
    features,
    ImageFilter
)

from moviepy.editor import (
    AudioFileClip,
    VideoClip,
    concatenate_videoclips
)

from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from google.auth.exceptions import RefreshError
from googleapiclient.errors import HttpError


# ==================================================
# 1. إعدادات المشروع
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

STORIES_DIR = BASE_DIR / "stories"
AUDIO_DIR = BASE_DIR / "audio"
OUTPUT_DIR = BASE_DIR / "output"
ASSETS_DIR = BASE_DIR / "assets"

for folder in (
    STORIES_DIR,
    AUDIO_DIR,
    OUTPUT_DIR,
    ASSETS_DIR
):
    folder.mkdir(parents=True, exist_ok=True)


# مفاتيح API

API_KEY = os.getenv("GEMINI_API_KEY")

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash"
)

GEMINI_MODELS = [
    model.strip()
    for model in os.getenv(
        "GEMINI_MODELS",
        GEMINI_MODEL
    ).split(",")
    if model.strip()
]


# الأصوات العربية

VOICE_A = os.getenv(
    "VOICE_A",
    "ar-SA-HamedNeural"
)

VOICE_B = os.getenv(
    "VOICE_B",
    "ar-SA-ZariyahNeural"
)

VOICE_RATE = os.getenv("VOICE_RATE", "+0%")
VOICE_VOLUME = os.getenv("VOICE_VOLUME", "+0%")


# إعدادات الفيديو

WIDTH = int(os.getenv("VIDEO_WIDTH", "720"))
HEIGHT = int(os.getenv("VIDEO_HEIGHT", "1280"))
FPS = int(os.getenv("VIDEO_FPS", "24"))

VIDEO_PRESET = os.getenv(
    "VIDEO_PRESET",
    "medium"
)


# إعدادات YouTube

YOUTUBE_PRIVACY = os.getenv(
    "YOUTUBE_PRIVACY",
    "private"
)

UPLOAD_TO_YOUTUBE = (
    os.getenv("UPLOAD_TO_YOUTUBE", "true").lower()
    == "true"
)

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload"
]


# إعدادات القصص

PLACES = [
    "kitchen",
    "room",
    "street",
    "garden",
    "school"
]

TOTAL_LINES_MIN = 10
TOTAL_LINES_MAX = 14


# الخطوط العربية

FONT_CANDIDATES = [
    os.getenv("ARABIC_FONT", ""),

    "/usr/share/fonts/truetype/noto/"
    "NotoSansArabic-Bold.ttf",

    "/usr/share/fonts/truetype/noto/"
    "NotoNaskhArabic-Bold.ttf",

    "/usr/share/fonts/truetype/dejavu/"
    "DejaVuSans-Bold.ttf",

    "C:/Windows/Fonts/arialbd.ttf"
]


# نظام التسجيل

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

log = logging.getLogger("arabic-shorts")


# ==================================================
# 2. أسلوب كتابة القصص
# ==================================================

STYLE = """
اكتب بالعربية الفصحى الحديثة حصراً.

استخدم أسلوباً طبيعياً وواضحاً ومناسباً للاستماع.

تجنب اللهجات العامية والتراكيب المتكلفة.

قواعد السيناريو:

1. افتتح القصة بخطاف قوي يثير الفضول فوراً.
2. لا تبدأ بتحية أو مقدمة طويلة.
3. امنح كل شخصية هدفاً ودافعاً وخوفاً أو سراً.
4. اجعل الحوار طبيعياً ومختلفاً بين الشخصيات.
5. اجعل كل جملة تضيف معلومة أو ترفع التوتر.
6. لا تكرر المعلومات نفسها.
7. اجعل الانتقال بين المشاهد منطقياً.
8. ابنِ تصاعداً درامياً واضحاً.
9. اجعل الذروة قوية ومقنعة.
10. اختم بمفاجأة منطقية أو نهاية مؤثرة.
11. تجنب الحشو والمبالغة غير الضرورية.
12. اجعل المحتوى مناسباً للجمهور العام.
13. لا تنسخ قصصاً أو حوارات منشورة.
"""


# ==================================================
# 3. البحث عن اتجاهات القصص
# ==================================================

def search_youtube_trends():

    if not YOUTUBE_API_KEY:
        log.info(
            "لم يتم تفعيل البحث عن الاتجاهات."
        )
        return []

    published_after = (
        datetime.now(timezone.utc)
        - timedelta(days=30)
    ).isoformat(
        timespec="seconds"
    ).replace("+00:00", "Z")

    params = {
        "part": "snippet",
        "q": "قصص عربية قصيرة",
        "type": "video",
        "order": "viewCount",
        "publishedAfter": published_after,
        "maxResults": 5,
        "regionCode": "MA",
        "relevanceLanguage": "ar",
        "key": YOUTUBE_API_KEY
    }

    try:

        response = requests.get(
            "https://www.googleapis.com/youtube/v3/search",
            params=params,
            timeout=(10, 25)
        )

        response.raise_for_status()

        items = response.json().get(
            "items",
            []
        )

        return [
            {
                "title": item.get(
                    "snippet", {}
                ).get("title", "")
            }
            for item in items
        ]

    except requests.RequestException as error:

        log.warning(
            "تعذر البحث عن الاتجاهات: %s",
            error
        )

        return []


# ==================================================
# 4. معالجة JSON
# ==================================================

def extract_json_text(raw_text):

    text = (raw_text or "").strip()

    text = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"\s*```$",
        "",
        text
    )

    start = text.find("{")
    end = text.rfind("}")

    if start < 0 or end <= start:
        raise ValueError(
            "لم يتم العثور على JSON صالح."
        )

    return text[start:end + 1]


# ==================================================
# 5. الاتصال بنموذج Gemini
# ==================================================

def ask_gemini(prompt, temperature=0.7):

    if not API_KEY:
        raise RuntimeError(
            "يجب إضافة GEMINI_API_KEY."
        )

    payload = {

        "contents": [
            {
                "parts": [
                    {
                        "text": prompt
                    }
                ]
            }
        ],

        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": temperature,
            "maxOutputTokens": 6000
        }
    }

    retryable = {
        408,
        429,
        500,
        502,
        503,
        504
    }

    last_error = None

    for model in GEMINI_MODELS:

        endpoint = (
            "https://generativelanguage.googleapis.com/"
            "v1beta/models/"
            f"{model}:generateContent"
        )

        log.info(
            "جاري استخدام النموذج: %s",
            model
        )

        for attempt in range(4):

            try:

                response = requests.post(
                    endpoint,
                    json=payload,
                    headers={
                        "x-goog-api-key": API_KEY,
                        "Content-Type": "application/json"
                    },
                    timeout=(20, 180)
                )

                if response.status_code in retryable:

                    raise requests.HTTPError(
                        f"خطأ مؤقت: {response.status_code}",
                        response=response
                    )

                response.raise_for_status()

                result = response.json()

                candidates = result.get(
                    "candidates",
                    []
                )

                if not candidates:
                    raise ValueError(
                        "لم يرجع Gemini أي نتيجة."
                    )

                parts = (
                    candidates[0]
                    .get("content", {})
                    .get("parts", [])
                )

                content = "".join(
                    part.get("text", "")
                    for part in parts
                )

                parsed = json.loads(
                    extract_json_text(content)
                )

                log.info(
                    "تم إنشاء المحتوى بنجاح."
                )

                return parsed

            except requests.HTTPError as error:

                last_error = error

                status = (
                    error.response.status_code
                    if error.response is not None
                    else None
                )

                if status not in retryable:
                    break

            except (
                requests.Timeout,
                requests.ConnectionError,
                ValueError
            ) as error:

                last_error = error

                log.warning(
                    "محاولة فاشلة: %s",
                    error
                )

            if attempt < 3:

                delay = min(
                    4 * (2 ** attempt),
                    30
                )

                time.sleep(delay)

    raise RuntimeError(
        f"فشل الاتصال بـ Gemini: {last_error}"
    )


# ==================================================
# نهاية الجزء الأول
# ==================================================

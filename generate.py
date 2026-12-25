
import os
import json
import time
import asyncio
from datetime import datetime, timedelta, timezone

import requests
import edge_tts
import numpy as np

from PIL import Image, ImageDraw, ImageFont, features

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


# =====================================
# CONFIGURATION
# =====================================

API_KEY = os.environ.get("GEMINI_API_KEY")
YOUTUBE_API_KEY = os.environ.get("YOUTUBE_API_KEY")

MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite"
]

VOICE_A = "ar-MA-JamalNeural"
VOICE_B = "ar-MA-MounaNeural"

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload"
]

WIDTH = 720
HEIGHT = 1280
FPS = 24

PLACES = [
    "kitchen",
    "room",
    "street",
    "garden",
    "school"
]


# =====================================
# 1. YOUTUBE TRENDS
# =====================================

def search_youtube_trends():

    if not YOUTUBE_API_KEY:
        print("YouTube trends disabled: API key missing.")
        return []

    url = "https://www.googleapis.com/youtube/v3/search"

    published_after = (
        datetime.now(timezone.utc)
        - timedelta(days=30)
    ).isoformat(timespec="seconds").replace("+00:00", "Z")

    params = {
        "part": "snippet",
        "q": "قصص مغربية قصيرة",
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
            url,
            params=params,
            timeout=30
        )

        response.raise_for_status()

        return [
            {
                "title": item["snippet"].get("title", "")
            }
            for item in response.json().get("items", [])
        ]

    except Exception as error:

        print("Trends error:", error)

        return []


# =====================================
# 2. MOROCCAN DARIJA STYLE
# =====================================

STYLE = """
أنت مغربي من المغرب وكتكتب الدارجة المغربية اليومية
بطريقة طبيعية جداً.

الدارجة خاصها تبان بحال شي مغربي كيهضر مع صاحبو،
ماشي بحال نص مترجم ولا نص مدرسي.

قواعد ضرورية:

- استعمل الدارجة المغربية فقط.
- ممنوع الفصحى والمصرية والشامية والخليجية.
- ممنوع الترجمة الحرفية من العربية.
- استعمل كلمات مغربية طبيعية حسب السياق:
  شنو، علاش، فين، كيفاش، واش، دابا،
  صافي، واخا، راه، بزاف، شوية،
  ديالي، ديالك، بغيت، مشيت، لقيت،
  شفت، عرفت، غادي، حيت، مازال.
- النفي يكون مغربي:
  ما عرفتش، ما شفتش، ما بغيتش، ما لقيتش.
- الجمل تكون قصيرة وسهلة فالسماع.
- ما تستعملش كلمات غريبة أو مخترعة.
- ما تكثرش من التعابير المغربية بلا سبب.
- ما تستعملش تعبير مغربي إلا كان مناسب للسياق.
- كل شخصية تهضر بطريقة طبيعية ومختلفة.
- الحوار خاصو يبان بحال الهضرة الحقيقية.
- استعمل كلمات مفهومة عند المغاربة من مختلف المناطق.
- تجنب الكلمات المحلية النادرة اللي ممكن ما يفهمهاش الجميع.
- ما تستعملش جمل طويلة ومعقدة.

مثال على الأسلوب:

A: آشنو هاد الصوت اللي سمعت؟
B: حتى أنا سمعتو، ولكن ما عرفت منين جا.
A: تسنا، واش الباب كان محلول؟
B: لا، أنا سديتو بيدي!

ما تنسخش المثال.
"""


# =====================================
# 3. GEMINI REQUEST
# =====================================

def ask_gemini(prompt, temperature):

    if not API_KEY:
        raise ValueError("GEMINI_API_KEY is missing.")

    data = {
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
            "maxOutputTokens": 4096
        }
    }

    last_error = None

    retryable_statuses = {
        408, 429, 500, 502, 503, 504
    }

    for model in MODELS:

        url = (
            "https://generativelanguage.googleapis.com/"
            f"v1beta/models/{model}:generateContent"
        )

        print("Trying Gemini model:", model)

        for attempt in range(4):

            try:

                response = requests.post(
                    url,
                    json=data,
                    headers={
                        "x-goog-api-key": API_KEY,
                        "Content-Type": "application/json"
                    },
                    timeout=(20, 180)
                )

                if response.status_code in retryable_statuses:

                    raise requests.exceptions.HTTPError(
                        f"Gemini temporary error "
                        f"{response.status_code}: "
                        f"{response.text[:1000]}",
                        response=response
                    )

                response.raise_for_status()

                result = response.json()

                candidates = result.get("candidates", [])

                if not candidates:

                    raise ValueError(
                        "Gemini returned no candidates: "
                        + json.dumps(
                            result,
                            ensure_ascii=False
                        )[:1500]
                    )

                parts = (
                    candidates[0]
                    .get("content", {})
                    .get("parts", [])
                )

                content = "".join(
                    part.get("text", "")
                    for part in parts
                    if not part.get("thought")
                ).strip()

                if not content:

                    raise ValueError(
                        "Gemini returned empty content."
                    )

                if content.startswith("```"):

                    content = content.replace(
                        "```json", "", 1
                    ).replace(
                        "```", ""
                    ).strip()

                story = json.loads(content)

                validate_story(story)

                print("Gemini success:", model)

                return story

            except requests.exceptions.HTTPError as error:

                last_error = error

                status = (
                    error.response.status_code
                    if error.response is not None
                    else None
                )

                print(
                    "Gemini HTTP error:",
                    model,
                    status,
                    str(error)[:500]
                )

                if status not in retryable_statuses:
                    break

            except (
                requests.exceptions.Timeout,
                requests.exceptions.ConnectionError
            ) as error:

                last_error = error

                print(
                    "Gemini connection error:",
                    model,
                    str(error)[:500]
                )

            except (
                ValueError,
                KeyError,
                IndexError
            ) as error:

                last_error = error

                print(
                    "Gemini response error:",
                    model,
                    str(error)[:500]
                )

            except Exception as error:

                last_error = error

                print(
                    "Unexpected Gemini error:",
                    model,
                    str(error)[:500]
                )

                break

            if attempt < 3:

                wait_time = min(
                    10 * (2 ** attempt),
                    60
                )

                print(
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)

        print("Switching to next Gemini model...")

    raise RuntimeError(
        "All Gemini models failed. "
        f"Last error: {last_error}"
    ) from last_error


# =====================================
# 4. STORY VALIDATION
# =====================================

def validate_story(story):

    if not isinstance(story, dict):
        raise ValueError("Story must be a JSON object.")

    if not isinstance(story.get("title"), str):
        raise ValueError("Missing story title.")

    if not story["title"].strip():
        raise ValueError("Story title is empty.")

    if not isinstance(story.get("scenes"), list):
        raise ValueError("Invalid scenes.")

    if not story["scenes"]:
        raise ValueError("Story has no scenes.")

    total_lines = 0

    for scene in story["scenes"]:

        if not isinstance(scene, dict):
            raise ValueError("Invalid scene object.")

        if scene.get("place") not in PLACES:
            scene["place"] = "room"

        dialogue = scene.get("dialogue")

        if not isinstance(dialogue, list) or not dialogue:
            raise ValueError("Invalid dialogue.")

        for line in dialogue:

            if not isinstance(line, dict):
                raise ValueError("Invalid dialogue line.")

            if line.get("speaker") not in ["A", "B"]:
                raise ValueError("Unknown speaker.")

            text = line.get("text")

            if not isinstance(text, str) or not text.strip():
                raise ValueError("Empty dialogue.")

            line["text"] = text.strip()

            total_lines += 1

    if total_lines < 6:
        raise ValueError("Story is too short.")

    if total_lines > 20:
        raise ValueError("Story is too long.")

    return True


# =====================================
# 5. GENERATE STORY
# =====================================

def generate_story():

    trends = search_youtube_trends()

    prompt = f"""
أنت كاتب سيناريوهات محترف لفيديوهات YouTube Shorts
موجهة للجمهور المغربي.

الهدف:
صناعة قصص قصيرة كتشد انتباه المشاهد من أول ثانية
وكتخليه باغي يعرف شنو غادي يوقع حتى للنهاية.

الشخصيات:

A: ياسين، ولد مغربي.
B: سلمى، بنت مغربية.

الشخصيتان فقط.
ممنوع الراوي.
ممنوع إضافة شخصيات أخرى.

{STYLE}

اختار تلقائياً فكرة جديدة من الأنواع التالية:

1. الغموض والأسرار.
2. الرعب الخفيف والتشويق.
3. أحداث غريبة وخيالية.
4. مفاجآت ونهايات غير متوقعة.
5. مواقف مضحكة من الحياة اليومية.
6. قصص إنسانية مؤثرة.
7. ألغاز ومواقف محيرة.

بدل النوع والفكرة من قصة لقصة.

شروط القصة:

- البداية تكون قوية من أول جملة.
- أول جملة تخلق الفضول.
- يكون مشكل أو سر واضح.
- الأحداث تتطور بطريقة منطقية.
- الحوار يكون طبيعي ومتبادل.
- كل جملة تكون مفهومة وسهلة فالسماع.
- النهاية تكون مفاجئة أو قوية.
- بلا مقدمات طويلة.
- ما تشرحش الأحداث للمتفرج.
- خلي المشاهد يفهم القصة من الحوار.
- ما تنسخش قصص أو فيديوهات الآخرين.
- القصة تكون مناسبة للجمهور العام.
- ما تستعملش العنف المفرط.

المدة:

- من 10 حتى 14 جملة حوارية.
- موزعة على 3 حتى 5 مشاهد.
- كل مشهد فيه حوار مناسب للمكان.
- الجمل قصيرة قدر الإمكان.

عناوين رائجة للاستلهام فقط:
{json.dumps(trends, ensure_ascii=False)}

رجع JSON صالح فقط بلا Markdown وبلا شرح.

الشكل المطلوب:

{{
  "title": "عنوان مغربي قصير ومشوق",
  "description": "وصف قصير للقصة",
  "hashtags": ["#Shorts", "#قصص_مغربية"],
  "tags": ["قصص مغربية", "قصص قصيرة", "الدارجة المغربية"],
  "scenes": [
    {{
      "place": "room",
      "dialogue": [
        {{"speaker": "A", "text": "جملة بالدارجة"}},
        {{"speaker": "B", "text": "جواب طبيعي"}}
      ]
    }}
  ]
}}

الأماكن المسموحة:
{", ".join(PLACES)}

الأولوية القصوى:
الدارجة المغربية الطبيعية، منطق القصة،
التشويق، والنهاية القوية.
"""

    draft = ask_gemini(prompt, 0.85)

    review = f"""
أنت مدقق لغوي مغربي صارم وكاتب سيناريو محترف.

راجع القصة التالية جملة بجملة.

المطلوب:

- صحح الدارجة باش تولي مغربية طبيعية.
- حيد الفصحى واللهجات المشرقية.
- حيد الكلمات الغريبة والترجمة الحرفية.
- خلي الحوار بحال الهضرة اليومية فالمغرب.
- حافظ على التشويق والمنطق والمفاجأة.
- ما تبدلش الفكرة الأصلية إلا كان فيها خلل.
- ما تزيد حتى شخصية جديدة.
- حافظ على A و B والأماكن.
- ما تختصرش القصة.
- ما تضفش تعابير مغربية مصطنعة.
- خدم بجمل قصيرة وسهلة للنطق.
- راجع كل جملة باش ما تبانش مترجمة.

{STYLE}

رجع JSON فقط وبنفس البنية.

القصة:
{json.dumps(draft, ensure_ascii=False)}
"""

    story = ask_gemini(review, 0.25)

    validate_story(story)

    os.makedirs("stories", exist_ok=True)

    with open(
        "stories/latest.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            story,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("Story created:", story["title"])

    return story


# =====================================
# 6. DRAWING HELPERS
# =====================================

def box(draw, xy, fill, radius=0):

    draw.rounded_rectangle(
        xy,
        radius=radius,
        fill=fill,
        outline="#3A2E2A",
        width=4
    )


def window(draw, x, y):

    box(
        draw,
        (x, y, x + 180, y + 200),
        "#BDE6FA",
        10
    )

    draw.line(
        (x + 90, y, x + 90, y + 200),
        fill="#3A2E2A",
        width=5
    )

    draw.line(
        (x, y + 100, x + 180, y + 100),
        fill="#3A2E2A",
        width=5
    )


# =====================================
# 7. BACKGROUNDS
# =====================================

def draw_background(place):

    walls = {
        "kitchen": "#FCE8C3",
        "room": "#E9D5EE",
        "school": "#D8EBD3",
        "street": "#9ED8F5",
        "garden": "#AEE2F8"
    }

    image = Image.new(
        "RGB",
        (WIDTH, HEIGHT),
        walls.get(place, "#E9D5EE")
    )

    d = ImageDraw.Draw(image)

    floor = 850

    base_color = image.getpixel((0, 0))

    for y in range(floor):

        light = 0.45 * (1 - y / floor)

        d.line(
            (0, y, WIDTH, y),
            fill=tuple(
                int(c + (255 - c) * light)
                for c in base_color
            )
        )

    if place in ["kitchen", "room", "school"]:

        d.rectangle(
            (0, floor, WIDTH, HEIGHT),
            fill="#C9996B"
        )

        for x in range(0, WIDTH, 90):

            d.line(
                (x, floor, x, HEIGHT),
                fill="#B38458",
                width=3
            )

    if place == "kitchen":

        for x in range(0, 600, 150):

            box(
                d,
                (x + 10, 200, x + 150, 370),
                "#B86F45",
                8
            )

        window(d, 270, 420)

        box(
            d,
            (-10, 700, 730, 880),
            "#D88C57"
        )

        box(
            d,
            (-10, 680, 730, 710),
            "#F4F0E8"
        )

        box(
            d,
            (560, 610, 650, 680),
            "#C9CED3",
            20
        )

        box(
            d,
            (60, 630, 110, 680),
            "#E84A5F",
            8
        )

    elif place == "room":

        window(d, 270, 250)

        box(
            d,
            (40, 620, 680, 860),
            "#B5485D",
            40
        )

        box(
            d,
            (20, 740, 700, 900),
            "#C75A6E",
            30
        )

        box(
            d,
            (70, 270, 200, 420),
            "#F6C445",
            6
        )

    elif place == "school":

        box(
            d,
            (100, 230, 620, 560),
            "#2F5D50",
            8
        )

        d.line(
            (150, 320, 450, 320),
            fill="white",
            width=6
        )

        d.line(
            (150, 390, 370, 390),
            fill="white",
            width=6
        )

        box(
            d,
            (40, 730, 680, 780),
            "#9B673F",
            8
        )

    elif place == "street":

        d.rectangle(
            (0, floor, WIDTH, HEIGHT),
            fill="#8E8E93"
        )

        buildings = [
            (-20, 430, "#E7B88A"),
            (200, 520, "#F3D9A4"),
            (420, 380, "#D99D7A"),
            (620, 500, "#E9C2A6")
        ]

        for x, top, color in buildings:

            box(
                d,
                (x, top, x + 210, floor),
                color
            )

            window(d, x + 15, top + 40)

    else:

        d.rectangle(
            (0, 760, WIDTH, HEIGHT),
            fill="#72B857"
        )

        d.ellipse(
            (540, 200, 660, 320),
            fill="#FFD54F"
        )

        for x in [20, 560]:

            box(
                d,
                (x + 55, 620, x + 95, 830),
                "#80502C"
            )

            d.ellipse(
                (x, 450, x + 150, 660),
                fill="#2E8B4E"
            )

        for x in range(60, WIDTH, 110):

            d.ellipse(
                (x, 1010, x + 26, 1036),
                fill="#FF7A9C"
            )

    return image


# =====================================
# 8. CHARACTERS
# =====================================

def draw_character(
    draw,
    x,
    y,
    character,
    mouth_open,
    blink
):

    boy = character == "A"

    shirt = "#E84A5F" if boy else "#3478D4"
    hair = "#39251F" if boy else "#241B18"
    skin = "#E3A87C" if boy else "#D59770"
    line = "#3A2E2A"

    for side in [-45, 45]:

        box(
            draw,
            (
                x + side - 25,
                y + 440,
                x + side + 25,
                y + 590
            ),
            "#35435E",
            10
        )

        box(
            draw,
            (
                x + side - 35,
                y + 570,
                x + side + 35,
                y + 610
            ),
            "#2A2220",
            18
        )

    for side in [-1, 1]:

        draw.line(
            (
                x + side * 70,
                y + 220,
                x + side * 125,
                y + 380
            ),
            fill=shirt,
            width=40
        )

        draw.ellipse(
            (
                x + side * 125 - 24,
                y + 360,
                x + side * 125 + 24,
                y + 408
            ),
            fill=skin
        )

    box(
        draw,
        (x - 85, y + 180, x + 85, y + 470),
        shirt,
        45
    )

    if not boy:

        draw.ellipse(
            (x - 118, y - 65, x + 118, y + 130),
            fill=hair
        )

        for side in [-105, 105]:

            draw.ellipse(
                (
                    x + side - 32,
                    y + 80,
                    x + side + 32,
                    y + 215
                ),
                fill=hair
            )

    draw.ellipse(
        (x - 100, y - 40, x + 100, y + 190),
        fill=skin,
        outline=line,
        width=4
    )

    draw.pieslice(
        (x - 105, y - 60, x + 105, y + 90),
        180,
        360,
        fill=hair
    )

    for side in [-40, 40]:

        ex = x + side

        if blink:

            draw.line(
                (ex - 16, y + 75, ex + 16, y + 75),
                fill=line,
                width=5
            )

        else:

            draw.ellipse(
                (ex - 18, y + 55, ex + 18, y + 95),
                fill="white",
                outline=line,
                width=3
            )

            draw.ellipse(
                (ex - 8, y + 66, ex + 8, y + 86),
                fill="#211A18"
            )

        draw.arc(
            (ex - 22, y + 32, ex + 22, y + 62),
            200,
            340,
            fill=hair,
            width=7
        )

    if mouth_open:

        draw.ellipse(
            (x - 24, y + 122, x + 24, y + 165),
            fill="#6D2525"
        )

        draw.ellipse(
            (x - 14, y + 147, x + 14, y + 163),
            fill="#E86A6A"
        )

    else:

        draw.arc(
            (x - 30, y + 105, x + 30, y + 150),
            20,
            160,
            fill="#6D2525",
            width=6
        )


# =====================================
# 9. SUBTITLES
# =====================================

FONT_PATHS = [
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
]


def load_font(size):

    if not features.check("raqm"):

        raise RuntimeError(
            "Arabic text needs libraqm/fribidi."
        )

    for path in FONT_PATHS:

        if os.path.exists(path):

            return ImageFont.truetype(
                path,
                size,
                layout_engine=ImageFont.Layout.RAQM
            )

    raise RuntimeError("No Arabic font found.")


def draw_subtitle(image, text, speaker):

    d = ImageDraw.Draw(image)

    font = load_font(46)

    rtl = {
        "direction": "rtl",
        "language": "ar"
    }

    lines = [""]

    for word in text.split():

        test = (
            lines[-1] + " " + word
        ).strip()

        if (
            lines[-1]
            and d.textlength(
                test,
                font=font,
                **rtl
            ) > 600
        ):

            lines.append(word)

        else:

            lines[-1] = test

    top = 140

    color = (
        "#E84A5F"
        if speaker == "A"
        else "#3478D4"
    )

    d.rounded_rectangle(
        (
            30,
            top,
            690,
            top + 40 + 78 * len(lines)
        ),
        radius=30,
        fill="white",
        outline=color,
        width=8
    )

    for i, value in enumerate(lines):

        d.text(
            (
                WIDTH / 2,
                top + 60 + 78 * i
            ),
            value,
            font=font,
            fill="#1F1F1F",
            anchor="mm",
            **rtl
        )


def draw_title(image, title):

    d = ImageDraw.Draw(image)

    rtl = {
        "direction": "rtl",
        "language": "ar"
    }

    size = 54

    font = load_font(size)

    while (
        size > 28
        and d.textlength(
            title,
            font=font,
            **rtl
        ) > 600
    ):

        size -= 2

        font = load_font(size)

    d.rounded_rectangle(
        (40, 25, 680, 120),
        radius=30,
        fill="#FFD54F"
    )

    d.text(
        (WIDTH / 2, 72),
        title,
        font=font,
        fill="#1F1F1F",
        anchor="mm",
        **rtl
    )


# =====================================
# 10. ANIMATION
# =====================================

def make_frame_function(
    place,
    speaker,
    text,
    speech,
    total,
    title=None
):

    background = draw_background(place)

    focus_x = (
        260
        if speaker == "A"
        else 460
    )

    def make_frame(t):

        image = background.copy()

        draw = ImageDraw.Draw(image)

        talking = (
            t < speech
            and int(t * 7) % 2 == 0
        )

        for name, x in [
            ("A", 200),
            ("B", 520)
        ]:

            active = (
                name == speaker
                and t < speech
            )

            bounce = (
                int(10 * abs(np.sin(t * 6)))
                if active
                else 0
            )

            blink = (
                t + (1.3 if name == "B" else 0)
            ) % 3 > 2.85

            draw.ellipse(
                (
                    x - 110,
                    1150,
                    x + 110,
                    1190
                ),
                fill="#6B5A4E"
            )

            draw_character(
                draw,
                x,
                560 - bounce,
                name,
                name == speaker and talking,
                blink
            )

        zoom = (
            1 + 0.07 * min(t / total, 1)
        )

        w = WIDTH / zoom
        h = HEIGHT / zoom

        left = (
            (WIDTH - w)
            * focus_x
            / WIDTH
        )

        top = (
            (HEIGHT - h)
            * 0.6
        )

        image = image.resize(
            (WIDTH, HEIGHT),
            Image.Resampling.BILINEAR,
            box=(
                left,
                top,
                left + w,
                top + h
            )
        )

        draw_subtitle(
            image,
            text,
            speaker
        )

        if title:

            draw_title(
                image,
                title
            )

        return np.array(image)

    return make_frame


# =====================================
# 11. VOICE GENERATION
# =====================================

async def create_voice(
    text,
    speaker,
    path
):

    voice = (
        VOICE_A
        if speaker == "A"
        else VOICE_B
    )

    communicate = edge_tts.Communicate(
        text,
        voice,
        rate="+0%"
    )

    await communicate.save(path)


# =====================================
# 12. CREATE VIDEO
# =====================================

def make_video(story):

    print("Creating cartoon story...")

    os.makedirs(
        "audio",
        exist_ok=True
    )

    video_clips = []
    audio_clips = []

    segment_number = 0
    final_video = None

    try:

        for scene_number, scene in enumerate(
            story["scenes"]
        ):

            print(
                "Preparing scene",
                scene_number + 1
            )

            for line in scene["dialogue"]:

                segment_number += 1

                speaker = line["speaker"]
                text = line["text"]

                audio_path = (
                    f"audio/dialogue_{segment_number}.mp3"
                )

                print(
                    "Generating voice:",
                    speaker
                )

                asyncio.run(
                    create_voice(
                        text,
                        speaker,
                        audio_path
                    )
                )

                audio = AudioFileClip(
                    audio_path
                )

                audio_clips.append(audio)

                duration = audio.duration

                total = duration + 0.25

                frame_function = make_frame_function(
                    scene["place"],
                    speaker,
                    text,
                    duration,
                    total,
                    (
                        story["title"]
                        if segment_number == 1
                        else None
                    )
                )

                clip = VideoClip(
                    make_frame=frame_function,
                    duration=total
                )

                clip = clip.set_audio(audio)

                video_clips.append(clip)

        if not video_clips:

            raise RuntimeError(
                "No video scenes created."
            )

        final_video = concatenate_videoclips(
            video_clips,
            method="compose"
        )

        final_video.write_videofile(
            "video.mp4",
            fps=FPS,
            codec="libx264",
            audio_codec="aac",
            preset="ultrafast",
            threads=2
        )

        print("CARTOON VIDEO CREATED!")

    finally:

        if final_video:

            try:
                final_video.close()
            except Exception:
                pass

        for clip in video_clips:

            try:
                clip.close()
            except Exception:
                pass

        for audio in audio_clips:

            try:
                audio.close()
            except Exception:
                pass


# =====================================
# 13. YOUTUBE UPLOAD
# =====================================

def upload_to_youtube(story):

    client_id = os.environ.get(
        "YOUTUBE_CLIENT_ID"
    )

    client_secret = os.environ.get(
        "YOUTUBE_CLIENT_SECRET"
    )

    refresh_token = os.environ.get(
        "YOUTUBE_REFRESH_TOKEN"
    )

    if not all([
        client_id,
        client_secret,
        refresh_token
    ]):

        raise ValueError(
            "YouTube OAuth secrets are missing."
        )

    if not os.path.exists("video.mp4"):

        raise FileNotFoundError(
            "video.mp4 was not found."
        )

    credentials = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=client_id,
        client_secret=client_secret,
        scopes=SCOPES
    )

    try:

        print("Refreshing YouTube credentials...")

        credentials.refresh(
            Request()
        )

        print(
            "OAuth authentication successful!"
        )

    except RefreshError as error:

        raise RuntimeError(
            "YouTube OAuth failed. "
            "Check your refresh token and OAuth credentials."
        ) from error

    youtube = build(
        "youtube",
        "v3",
        credentials=credentials
    )

    title = story["title"][:95]

    hashtags = story.get(
        "hashtags",
        ["#Shorts", "#قصص_مغربية"]
    )

    description = (
        story.get("description", "")
        + "\n\n"
        + " ".join(hashtags)
    )

    tags = story.get(
        "tags",
        [
            "قصص مغربية",
            "قصص قصيرة",
            "الدارجة المغربية"
        ]
    )

    tags = list(
        dict.fromkeys(
            tags + ["Shorts"]
        )
    )[:30]

    body = {

        "snippet": {

            "title": title,

            "description": description[:4900],

            "tags": tags,

            "categoryId": "24"
        },

        "status": {

            "privacyStatus": "private",

            "selfDeclaredMadeForKids": False
        }
    }

    media = MediaFileUpload(
        "video.mp4",
        mimetype="video/mp4",
        resumable=True
    )

    upload_request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media
    )

    try:

        response = upload_request.execute(
            num_retries=3
        )

        print("YOUTUBE UPLOAD SUCCESS!")

        print(
            "Video ID:",
            response["id"]
        )

        print(
            "Video URL:",
            "https://www.youtube.com/watch?v="
            + response["id"]
        )

        os.makedirs(
            "stories",
            exist_ok=True
        )

        with open(
            "stories/uploaded.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                response,
                file,
                ensure_ascii=False,
                indent=2
            )

    except HttpError as error:

        print(
            "YouTube API upload error:",
            error
        )

        raise


# =====================================
# 14. MAIN
# =====================================

if __name__ == "__main__":

    if not API_KEY:

        raise ValueError(
            "GEMINI_API_KEY is missing"
        )

    story = generate_story()

    make_video(story)

    upload_to_youtube(story)

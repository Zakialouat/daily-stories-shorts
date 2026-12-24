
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
    concatenate_videoclips,
    concatenate_audioclips
)

from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from google.auth.exceptions import RefreshError
from googleapiclient.errors import HttpError


API_KEY = os.environ.get("GEMINI_API_KEY")
YOUTUBE_API_KEY = os.environ.get("YOUTUBE_API_KEY")

# Better model first; the old one is the fallback
MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]

# A = Yassine (male voice), B = Salma (female voice)
VOICE_A = "ar-MA-JamalNeural"
VOICE_B = "ar-MA-MounaNeural"

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload"
]

WIDTH = 720
HEIGHT = 1280
FPS = 24


# =====================================
# 1. YOUTUBE TRENDS
# =====================================

def search_youtube_trends():

    if not YOUTUBE_API_KEY:
        return []

    url = "https://www.googleapis.com/youtube/v3/search"

    published_after = (
        datetime.now(timezone.utc)
        - timedelta(days=30)
    ).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )

    params = {
        "part": "snippet",
        "q": "قصص قصيرة مغربية",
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
# 2. GENERATE MOROCCAN STORY
# =====================================

PLACES = ["kitchen", "room", "street", "garden", "school"]

STYLE = """
قواعد الدارجة:
- الدارجة المغربية ديال الدار والزنقة، بحال جوج خوت كيهضرو. ماشي ترجمة من الفصحى.
- جمل قصيرة (من 3 حتى 9 كلمات).
- النفي: "ما...ش" (ما لقيتش، ما بغيتش). المستقبل: "غادي" أو "غا". المضارع: "كـ" (كنقلب، كتضحك).
- استعمل: شنو، فين، علاش، كيفاش، واش، دابا، بزاف، شوية، عافاك، ياك، زعما، ناري، صافي.
- ممنوع: لقد، سوف، لماذا، ماذا، الذي، التي، هكذا، جداً، "لي" بمعنى "ليا" فغير بلاصتها، وكلمات مصرية أو شامية.
- ما تحشرش التعابير، وما تخترعش كلمات.

مثال على المستوى المطلوب (ما تنسخوش):
A: سلمى، فين مشات الخبزة؟
B: أنا؟ ما شفت والو.
A: وهاد الفتات فحوايجك؟
B: هادا... هادا غير ديال البارح.
A: البارح ما شريناش الخبز!
B: صافي، خليت ليك الطرف الصغير.
"""


def ask_gemini(prompt, temperature):

    data = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": temperature
        }
    }

    last_error = None

    for model in MODELS:

        url = (
            "https://generativelanguage.googleapis.com/"
            f"v1beta/models/{model}:generateContent"
        )

        for attempt in range(3):

            try:
                response = requests.post(
                    url,
                    json=data,
                    headers={"x-goog-api-key": API_KEY},
                    timeout=120
                )
                response.raise_for_status()

                parts = response.json()["candidates"][0]["content"]["parts"]

                story = json.loads("".join(
                    p.get("text", "") for p in parts if not p.get("thought")
                ))

                validate_story(story)

                return story

            except Exception as error:
                last_error = error
                print("Gemini error:", model, error)
                time.sleep(10 * (attempt + 1))

    raise RuntimeError("Gemini failed with all models.") from last_error


def validate_story(story):

    if not story.get("title") or not story.get("scenes"):
        raise ValueError("Incomplete story.")

    for scene in story["scenes"]:

        if scene.get("place") not in PLACES:
            scene["place"] = "room"

        if not isinstance(scene.get("dialogue"), list) or not scene["dialogue"]:
            raise ValueError("Invalid dialogue.")

        for line in scene["dialogue"]:

            if line.get("speaker") not in ["A", "B"]:
                raise ValueError("Unknown speaker.")

            if not line.get("text"):
                raise ValueError("Empty dialogue.")


def generate_story():

    trends = search_youtube_trends()

    prompt = f"""
أنت كاتب مغربي كتكتب سكيتشات قصيرة ومضحكة للعائلة.

الشخصيات: ياسين (A، ولد) وسلمى (B، ختو). بلا راوي.
{STYLE}
القصة:
- فكرة وحدة بسيطة من الحياة اليومية، فيها مشكل واضح من أول جملة.
- كل جملة جواب منطقي على اللي قبلها.
- النهاية مفاجأة مضحكة مرتبطة بالبداية.
- من 8 حتى 12 جملة، موزعين على 3 حتى 5 مشاهد.
- بلا عنف ولا رعب.

عناوين رائجة (غير للاستلهام): {json.dumps(trends, ensure_ascii=False)}

رجع JSON فقط:
{{
  "title": "...",
  "description": "...",
  "hashtags": ["#Shorts", "#قصص_مغربية"],
  "tags": ["قصص مغربية", "الدارجة المغربية"],
  "scenes": [
    {{"place": "kitchen", "dialogue": [{{"speaker": "A", "text": "..."}}]}}
  ]
}}
place خاصها تكون وحدة من: {", ".join(PLACES)}
"""

    draft = ask_gemini(prompt, 0.8)

    review = f"""
أنت مدقق مغربي صارم. راجع هاد السيناريو جملة بجملة.
بدل أي جملة ما يقولهاش مغربي فالهضرة العادية، وصلح المنطق والنكتة إلا كانت باردة.
{STYLE}
حافظ على نفس شكل JSON وقيم speaker و place. رجع JSON فقط.

{json.dumps(draft, ensure_ascii=False)}
"""

    story = ask_gemini(review, 0.3)

    os.makedirs("stories", exist_ok=True)

    with open("stories/latest.json", "w", encoding="utf-8") as file:
        json.dump(story, file, ensure_ascii=False, indent=2)

    print("Story created:", story["title"])

    return story


# =====================================
# 3. DRAW BACKGROUNDS
# =====================================

def box(draw, xy, fill, radius=0):
    draw.rounded_rectangle(xy, radius=radius, fill=fill,
                           outline="#3A2E2A", width=4)


def window(draw, x, y):
    box(draw, (x, y, x + 180, y + 200), "#BDE6FA", 10)
    draw.line((x + 90, y, x + 90, y + 200), fill="#3A2E2A", width=5)
    draw.line((x, y + 100, x + 180, y + 100), fill="#3A2E2A", width=5)


def draw_background(place):

    walls = {"kitchen": "#FCE8C3", "room": "#E9D5EE", "school": "#D8EBD3",
             "street": "#9ED8F5", "garden": "#AEE2F8"}

    image = Image.new("RGB", (WIDTH, HEIGHT), walls[place])
    d = ImageDraw.Draw(image)
    floor = 850

    base_color = image.getpixel((0, 0))
    for y in range(floor):
        light = 0.45 * (1 - y / floor)
        d.line((0, y, WIDTH, y), fill=tuple(
            int(c + (255 - c) * light) for c in base_color))

    if place in ["kitchen", "room", "school"]:
        d.rectangle((0, floor, WIDTH, HEIGHT), fill="#C9996B")
        for x in range(0, WIDTH, 90):
            d.line((x, floor, x, HEIGHT), fill="#B38458", width=3)

    if place == "kitchen":
        for x in range(0, 600, 150):
            box(d, (x + 10, 200, x + 150, 370), "#B86F45", 8)
        window(d, 270, 420)
        box(d, (-10, 700, 730, 880), "#D88C57")
        box(d, (-10, 680, 730, 710), "#F4F0E8")
        box(d, (560, 610, 650, 680), "#C9CED3", 20)   # pot
        box(d, (60, 630, 110, 680), "#E84A5F", 8)     # jar

    elif place == "room":
        window(d, 270, 250)
        box(d, (40, 620, 680, 860), "#B5485D", 40)    # sofa
        box(d, (20, 740, 700, 900), "#C75A6E", 30)
        box(d, (70, 270, 200, 420), "#F6C445", 6)     # picture

    elif place == "school":
        box(d, (100, 230, 620, 560), "#2F5D50", 8)    # blackboard
        d.line((150, 320, 450, 320), fill="white", width=6)
        d.line((150, 390, 370, 390), fill="white", width=6)
        box(d, (40, 730, 680, 780), "#9B673F", 8)

    elif place == "street":
        d.rectangle((0, floor, WIDTH, HEIGHT), fill="#8E8E93")
        for x, top, color in [(-20, 430, "#E7B88A"), (200, 520, "#F3D9A4"),
                              (420, 380, "#D99D7A"), (620, 500, "#E9C2A6")]:
            box(d, (x, top, x + 210, floor), color)
            window(d, x + 15, top + 40)

    else:  # garden
        d.rectangle((0, 760, WIDTH, HEIGHT), fill="#72B857")
        d.ellipse((540, 200, 660, 320), fill="#FFD54F")
        for x in [20, 560]:
            box(d, (x + 55, 620, x + 95, 830), "#80502C")
            d.ellipse((x, 450, x + 150, 660), fill="#2E8B4E")
        for x in range(60, WIDTH, 110):
            d.ellipse((x, 1010, x + 26, 1036), fill="#FF7A9C")

    return image


# =====================================
# 4. DRAW CHARACTERS
# =====================================

def draw_character(draw, x, y, character, mouth_open, blink):

    boy = character == "A"
    shirt = "#E84A5F" if boy else "#3478D4"
    hair = "#39251F" if boy else "#241B18"
    skin = "#E3A87C" if boy else "#D59770"
    line = "#3A2E2A"

    # Legs and shoes
    for side in [-45, 45]:
        box(draw, (x + side - 25, y + 440, x + side + 25, y + 590), "#35435E", 10)
        box(draw, (x + side - 35, y + 570, x + side + 35, y + 610), "#2A2220", 18)

    # Arms
    for side in [-1, 1]:
        draw.line((x + side * 70, y + 220, x + side * 125, y + 380),
                  fill=shirt, width=40)
        draw.ellipse((x + side * 125 - 24, y + 360,
                      x + side * 125 + 24, y + 408), fill=skin)

    box(draw, (x - 85, y + 180, x + 85, y + 470), shirt, 45)

    # Long hair behind the girl's head
    if not boy:
        draw.ellipse((x - 118, y - 65, x + 118, y + 130), fill=hair)
        for side in [-105, 105]:  # pigtails
            draw.ellipse((x + side - 32, y + 80, x + side + 32, y + 215),
                         fill=hair)

    draw.ellipse((x - 100, y - 40, x + 100, y + 190), fill=skin,
                 outline=line, width=4)
    draw.pieslice((x - 105, y - 60, x + 105, y + 90), 180, 360, fill=hair)

    for side in [-40, 40]:
        ex = x + side
        if blink:
            draw.line((ex - 16, y + 75, ex + 16, y + 75), fill=line, width=5)
        else:
            draw.ellipse((ex - 18, y + 55, ex + 18, y + 95), fill="white",
                         outline=line, width=3)
            draw.ellipse((ex - 8, y + 66, ex + 8, y + 86), fill="#211A18")
        draw.arc((ex - 22, y + 32, ex + 22, y + 62), 200, 340,
                 fill=hair, width=7)

    if mouth_open:
        draw.ellipse((x - 24, y + 122, x + 24, y + 165), fill="#6D2525")
        draw.ellipse((x - 14, y + 147, x + 14, y + 163), fill="#E86A6A")
    else:
        draw.arc((x - 30, y + 105, x + 30, y + 150), 20, 160,
                 fill="#6D2525", width=6)


# =====================================
# 5. SUBTITLES AND FRAMES
# =====================================

FONT_PATHS = [
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
]


def load_font(size):

    if not features.check("raqm"):
        raise RuntimeError("Arabic text needs libraqm/fribidi (apt: libfribidi0).")

    for path in FONT_PATHS:
        if os.path.exists(path):
            return ImageFont.truetype(path, size,
                                      layout_engine=ImageFont.Layout.RAQM)

    raise RuntimeError("No Arabic font found.")


def draw_subtitle(image, text, speaker):

    d = ImageDraw.Draw(image)
    font = load_font(46)
    rtl = {"direction": "rtl", "language": "ar"}

    lines = [""]
    for word in text.split():
        test = (lines[-1] + " " + word).strip()
        if lines[-1] and d.textlength(test, font=font, **rtl) > 600:
            lines.append(word)
        else:
            lines[-1] = test

    top = 140
    color = "#E84A5F" if speaker == "A" else "#3478D4"
    d.rounded_rectangle((30, top, 690, top + 40 + 78 * len(lines)),
                        radius=30, fill="white", outline=color, width=8)

    for i, value in enumerate(lines):
        d.text((WIDTH / 2, top + 60 + 78 * i), value, font=font,
               fill="#1F1F1F", anchor="mm", **rtl)


def draw_title(image, title):

    d = ImageDraw.Draw(image)
    rtl = {"direction": "rtl", "language": "ar"}
    size = 54
    font = load_font(size)

    while size > 28 and d.textlength(title, font=font, **rtl) > 600:
        size -= 2
        font = load_font(size)

    d.rounded_rectangle((40, 25, 680, 120), radius=30, fill="#FFD54F")
    d.text((WIDTH / 2, 72), title, font=font, fill="#1F1F1F",
           anchor="mm", **rtl)


def make_frame_function(place, speaker, text, speech, total, title=None):

    background = draw_background(place)
    focus_x = 260 if speaker == "A" else 460

    def make_frame(t):

        image = background.copy()
        draw = ImageDraw.Draw(image)
        talking = t < speech and int(t * 7) % 2 == 0

        for name, x in [("A", 200), ("B", 520)]:
            active = name == speaker and t < speech
            bounce = int(10 * abs(np.sin(t * 6))) if active else 0
            blink = (t + (1.3 if name == "B" else 0)) % 3 > 2.85
            draw.ellipse((x - 110, 1150, x + 110, 1190), fill="#6B5A4E")
            draw_character(draw, x, 560 - bounce, name,
                           name == speaker and talking, blink)

        # Gentle camera zoom toward the speaker
        zoom = 1 + 0.07 * min(t / total, 1)
        w, h = WIDTH / zoom, HEIGHT / zoom
        left = (WIDTH - w) * focus_x / WIDTH
        top = (HEIGHT - h) * 0.6
        image = image.resize(
            (WIDTH, HEIGHT), Image.BILINEAR,
            box=(left, top, left + w, top + h)
        )

        # Text is drawn after the zoom so it stays still
        draw_subtitle(image, text, speaker)
        if title:
            draw_title(image, title)

        return np.array(image)

    return make_frame


# =====================================
# 6. CREATE CHARACTER VOICES
# =====================================

async def create_voice(text, speaker, path):

    voice = (
        VOICE_A if speaker == "A"
        else VOICE_B
    )

    communicate = edge_tts.Communicate(
        text,
        voice,
        rate="+0%"
    )

    await communicate.save(path)


# =====================================
# 7. CREATE CARTOON VIDEO
# =====================================

def make_video(story):

    print("Creating cartoon story...")

    os.makedirs("audio", exist_ok=True)

    video_clips = []
    audio_clips = []

    segment_number = 0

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

                audio = AudioFileClip(audio_path)

                duration = audio.duration

                # Short pause after each line
                total = duration + 0.25

                frame_function = make_frame_function(
                    scene["place"],
                    speaker,
                    text,
                    duration,
                    total,
                    story["title"] if segment_number == 1 else None
                )

                clip = VideoClip(
                    make_frame=frame_function,
                    duration=total
                )

                clip = clip.set_audio(audio)

                video_clips.append(clip)
                audio_clips.append(audio)

        if not video_clips:
            raise RuntimeError("No video scenes created.")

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

        final_video.close()

    finally:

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
# 8. UPLOAD TO YOUTUBE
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

        credentials.refresh(Request())

        print("OAuth authentication successful!")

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
        ["#Shorts", "#قصص_كرتونية"]
    )

    description = (
        story.get("description", "")
        + "\n\n"
        + " ".join(hashtags)
    )

    tags = story.get(
        "tags",
        ["قصص كرتونية", "الدارجة المغربية"]
    )

    tags = list(dict.fromkeys(
        tags + ["Shorts"]
    ))[:30]

    body = {

        "snippet": {

            "title": title,

            "description": description[:4900],

            "tags": tags,

            "categoryId": "24"
        },

        "status": {

            "privacyStatus": "private",

            "selfDeclaredMadeForKids": True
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

        os.makedirs("stories", exist_ok=True)

        with open(
            "stories/uploaded.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                response,
                f,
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
# 9. MAIN
# =====================================

if __name__ == "__main__":

    if not API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is missing"
        )

    story = generate_story()

    make_video(story)

    upload_to_youtube(story)

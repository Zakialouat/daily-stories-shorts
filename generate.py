
import os
import json
import time
import asyncio
import urllib.request
from datetime import datetime, timedelta, timezone

import requests
import edge_tts
import numpy as np

from PIL import Image, ImageDraw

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

MODEL = "gemini-3.5-flash-lite"

VOICE_A = "ar-MA-MounaNeural"
VOICE_B = "ar-MA-JamalNeural"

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

def generate_story():

    trends = search_youtube_trends()

    prompt = f"""
أنت كاتب قصص كرتونية محترف للأطفال والعائلات.

اكتب قصة أصلية كاملة بالدارجة المغربية الطبيعية.

مواضيع الفيديوهات الرائجة للاستلهام فقط:
{json.dumps(trends, ensure_ascii=False)}

الشروط:
- القصة بالدارجة المغربية فقط.
- قصة واحدة مترابطة من البداية للنهاية.
- شخصيتان فقط: A و B.
- الشخصيات هما ياسين وسلمى.
- حوار طبيعي وممتع بين الشخصيتين.
- كل شخصية تتكلم بنفسها، لا تستعمل راوياً.
- لا تستعمل العربية الفصحى.
- بداية مشوقة ونهاية جميلة أو مفاجئة.
- القصة مناسبة للعائلات.
- بدون عنف أو رعب.
- من 8 إلى 12 جملة حوارية.
- كل جملة قصيرة وسهلة النطق.
- المشاهد تكون متتابعة وتكمل بعضها.

أعد JSON فقط بهذا الشكل:

{{
"title": "عنوان القصة بالدارجة",
"description": "وصف قصير",
"hashtags": ["#Shorts", "#قصص_كرتونية"],
"tags": ["قصص كرتونية", "الدارجة المغربية"],
"scenes": [
{{
"background": "وصف المكان",
"dialogue": [
{{"speaker": "A", "text": "الجملة بالدارجة"}},
{{"speaker": "B", "text": "الجواب بالدارجة"}}
]
}}
]
}}

يجب أن تحتوي القصة على 4 إلى 6 مشاهد.
كل مشهد يحتوي على جملتين أو أكثر.
استعمل A و B فقط كأسماء للمتحدثين.
"""

    url = (
        "https://generativelanguage.googleapis.com/"
        f"v1beta/models/{MODEL}:generateContent"
    )

    data = {
        "contents": [{
            "parts": [{"text": prompt}]
        }],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.9
        }
    }

    result = None

    for attempt in range(4):

        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(data).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": API_KEY
                },
                method="POST"
            )

            with urllib.request.urlopen(
                req, timeout=90
            ) as response:
                result = json.loads(
                    response.read().decode("utf-8")
                )

            break

        except Exception as error:

            print("Gemini error:", error)

            if attempt == 3:
                raise

            time.sleep(10 * (attempt + 1))

    raw = (
        result["candidates"][0]
        ["content"]["parts"][0]["text"]
    )

    story = json.loads(raw)

    if not story.get("scenes"):
        raise ValueError("No scenes generated.")

    for scene in story["scenes"]:

        if not isinstance(scene.get("dialogue"), list):
            raise ValueError("Invalid dialogue.")

        for line in scene["dialogue"]:

            if line.get("speaker") not in ["A", "B"]:
                line["speaker"] = "A"

            if not line.get("text"):
                raise ValueError("Empty dialogue.")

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
# 3. DRAW CARTOON BACKGROUND
# =====================================

def draw_background(draw, scene_number):

    palettes = [
        ("#87CEEB", "#65A94D"),
        ("#F5D6A5", "#C58A50"),
        ("#A7D8F0", "#5EAD82"),
        ("#F7C8A5", "#D68B70"),
        ("#B9C9F0", "#638E9E"),
        ("#FFE0A8", "#83B77A")
    ]

    sky, ground = palettes[
        scene_number % len(palettes)
    ]

    draw.rectangle(
        (0, 0, WIDTH, HEIGHT),
        fill=sky
    )

    draw.rectangle(
        (0, 850, WIDTH, HEIGHT),
        fill=ground
    )

    # Sun
    draw.ellipse(
        (530, 90, 650, 210),
        fill="#FFD54F"
    )

    # Clouds
    for x, y in [(100, 160), (340, 260)]:

        draw.ellipse(
            (x, y, x + 100, y + 50),
            fill="white"
        )

        draw.ellipse(
            (x + 35, y - 25, x + 125, y + 45),
            fill="white"
        )

    # Simple buildings
    draw.rectangle(
        (0, 610, 150, 900),
        fill="#E7B88A"
    )

    draw.rectangle(
        (570, 570, 720, 900),
        fill="#D99D7A"
    )

    # Windows
    for x in [25, 85, 595, 655]:

        draw.rectangle(
            (x, 670, x + 35, 725),
            fill="#8BC9E8"
        )

    # Trees
    for x in [190, 540]:

        draw.rectangle(
            (x + 25, 760, x + 55, 920),
            fill="#80502C"
        )

        draw.ellipse(
            (x - 20, 680, x + 100, 810),
            fill="#267C46"
        )


# =====================================
# 4. DRAW CARTOON CHARACTERS
# =====================================

def draw_character(draw, x, y, character, speaking):

    if character == "A":

        shirt = "#E84A5F"
        hair = "#39251F"
        skin = "#D99A70"

    else:

        shirt = "#3478D4"
        hair = "#241B18"
        skin = "#C98962"

    # Body
    draw.rounded_rectangle(
        (x - 85, y + 180, x + 85, y + 470),
        radius=35,
        fill=shirt
    )

    # Neck
    draw.rectangle(
        (x - 22, y + 140, x + 22, y + 210),
        fill=skin
    )

    # Head
    draw.ellipse(
        (x - 95, y - 35, x + 95, y + 175),
        fill=skin
    )

    # Hair
    draw.pieslice(
        (x - 100, y - 65, x + 100, y + 110),
        180,
        360,
        fill=hair
    )

    # Eyes
    draw.ellipse(
        (x - 48, y + 65, x - 28, y + 88),
        fill="white"
    )

    draw.ellipse(
        (x + 28, y + 65, x + 48, y + 88),
        fill="white"
    )

    draw.ellipse(
        (x - 41, y + 70, x - 33, y + 82),
        fill="#211A18"
    )

    draw.ellipse(
        (x + 35, y + 70, x + 43, y + 82),
        fill="#211A18"
    )

    # Mouth animation
    if speaking:
        draw.ellipse(
            (x - 18, y + 112, x + 18, y + 148),
            fill="#6D2525"
        )
    else:
        draw.arc(
            (x - 20, y + 110, x + 20, y + 145),
            10,
            170,
            fill="#6D2525",
            width=5
        )

    # Speech bubble
    if speaking:

        draw.ellipse(
            (x - 125, y - 130, x + 125, y - 55),
            fill="white",
            outline="#333333",
            width=4
        )

        for dot in [-25, 0, 25]:

            draw.ellipse(
                (x + dot - 6, y - 100,
                 x + dot + 6, y - 88),
                fill="#333333"
            )


# =====================================
# 5. DRAW ANIMATED FRAME
# =====================================

def make_frame_function(scene_number, speaker):

    def make_frame(t):

        image = Image.new(
            "RGB",
            (WIDTH, HEIGHT),
            "white"
        )

        draw = ImageDraw.Draw(image)

        draw_background(
            draw,
            scene_number
        )

        # Small movement while speaking
        movement = int(
            8 * abs(np.sin(t * 5))
        )

        draw_character(
            draw,
            220,
            450 + movement,
            "A",
            speaker == "A" and int(t * 8) % 2 == 0
        )

        draw_character(
            draw,
            500,
            450 + movement,
            "B",
            speaker == "B" and int(t * 8) % 2 == 0
        )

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
        rate="+5%"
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

                frame_function = make_frame_function(
                    scene_number,
                    speaker
                )

                clip = VideoClip(
                    make_frame=frame_function,
                    duration=duration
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

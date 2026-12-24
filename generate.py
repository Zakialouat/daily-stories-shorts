import os
import json
import time
import asyncio
import urllib.request
import urllib.error
from datetime import datetime, timedelta, timezone

import requests
import edge_tts

from moviepy.editor import (
    ImageClip,
    AudioFileClip,
    concatenate_videoclips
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
VOICE = "ar-MA-MounaNeural"

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload"
]


# =====================================
# 1. SEARCH POPULAR YOUTUBE VIDEOS
# =====================================

def search_youtube_trends():

    if not YOUTUBE_API_KEY:
        print("WARNING: YOUTUBE_API_KEY missing.")
        print("Using original story ideas instead.")
        return []

    print("Searching popular YouTube videos...")

    url = "https://www.googleapis.com/youtube/v3/search"

    published_after = (
        datetime.now(timezone.utc) -
        timedelta(days=30)
    ).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )

    params = {
        "part": "snippet",
        "q": "قصص أطفال قصص قصيرة",
        "type": "video",
        "order": "viewCount",
        "publishedAfter": published_after,
        "maxResults": 10,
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

        data = response.json()

        trends = []

        for item in data.get("items", []):

            snippet = item.get("snippet", {})

            trends.append({
                "title": snippet.get("title", ""),
                "description": snippet.get(
                    "description", ""
                )[:300],
                "channel": snippet.get(
                    "channelTitle", ""
                ),
                "published": snippet.get(
                    "publishedAt", ""
                )
            })

        print("Found", len(trends), "popular videos.")

        return trends

    except Exception as error:

        print("YouTube search error:", error)

        return []


# =====================================
# 2. GENERATE ORIGINAL STORY
# =====================================

def generate_story():

    trends = search_youtube_trends()

    trends_text = json.dumps(
        trends,
        ensure_ascii=False,
        indent=2
    )

    prompt = f"""
أنت كاتب محترف لقصص الفيديوهات القصيرة العربية.

هذه معلومات عن فيديوهات مشهورة في مجال القصص:

{trends_text}

حلل المواضيع والعناوين التي تجذب الاهتمام.

مهم جداً:
- لا تنسخ أي قصة موجودة.
- لا تعيد كتابة فيديو مشهور بنفس الأحداث.
- أنشئ قصة أصلية تماماً.
- استعمل الاتجاهات فقط لاختيار أفكار جذابة.
- القصة مناسبة للأطفال والعائلات.
- تجنب الرعب العنيف والمشاهد المخيفة جداً.
- اجعل البداية مشوقة.
- اجعل النهاية مفاجئة ولطيفة.
- اجعل القصة مناسبة لفيديو Shorts مدته حوالي 60 ثانية.
- اكتب باللغة العربية الواضحة.

أعد JSON فقط بهذا الشكل:

{{
"title": "عنوان جذاب",
"story": "نص القصة",
"description": "وصف الفيديو",
"hashtags": [
"#Shorts",
"#قصص_أطفال",
"#قصص_قصيرة"
],
"tags": [
"قصص أطفال",
"قصص قصيرة",
"حكايات"
],
"scenes": [
"beautiful cartoon village",
"cute cartoon character",
"magical forest",
"colorful cartoon house",
"happy cartoon ending"
]
}}

اجعل scenes خمس عبارات بحث بالإنجليزية.
"""

    url = (
        "https://generativelanguage.googleapis.com/"
        f"v1beta/models/{MODEL}:generateContent"
    )

    data = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ],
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

        except urllib.error.HTTPError as error:

            print("Gemini error:", error.code)

            if error.code not in (
                429, 500, 502, 503, 504
            ) or attempt == 3:

                raise

            time.sleep(10 * (attempt + 1))

    if not result or not result.get("candidates"):

        raise RuntimeError(
            "Gemini did not return a valid story."
        )

    raw_text = (
        result["candidates"][0]
        ["content"]["parts"][0]["text"]
    )

    story = json.loads(raw_text)

    required = [
        "title", "story", "scenes"
    ]

    for key in required:

        if key not in story:

            raise ValueError(
                f"Missing story field: {key}"
            )

    story.setdefault(
        "description",
        story["story"]
    )

    story.setdefault(
        "hashtags",
        ["#Shorts", "#قصص_أطفال"]
    )

    story.setdefault(
        "tags",
        ["قصص أطفال", "قصص قصيرة"]
    )

    os.makedirs("stories", exist_ok=True)

    with open(
        "stories/latest.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            story,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("Original story:", story["title"])

    return story


# =====================================
# 3. DOWNLOAD IMAGES
# =====================================

def download_image(query, number):

    url = "https://commons.wikimedia.org/w/api.php"

    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": 6,
        "gsrlimit": 5,
        "prop": "imageinfo",
        "iiprop": "url",
        "iiurlwidth": 1200,
        "format": "json"
    }

    headers = {
        "User-Agent": "DailyStoriesBot/1.0"
    }

    try:

        response = requests.get(
            url,
            params=params,
            headers=headers,
            timeout=30
        )

        response.raise_for_status()

        pages = response.json().get(
            "query", {}
        ).get("pages", {})

        for page in pages.values():

            info = page.get(
                "imageinfo", [{}]
            )[0]

            image_url = (
                info.get("thumburl") or
                info.get("url")
            )

            if image_url:

                image = requests.get(
                    image_url,
                    headers=headers,
                    timeout=30
                )

                image.raise_for_status()

                path = f"image_{number}.jpg"

                with open(path, "wb") as f:

                    f.write(image.content)

                return path

    except Exception as error:

        print("Image search error:", error)

    fallback = (
        f"https://picsum.photos/1080/1920?random={number}"
    )

    image = requests.get(
        fallback,
        timeout=30
    )

    image.raise_for_status()

    path = f"image_{number}.jpg"

    with open(path, "wb") as f:

        f.write(image.content)

    return path


# =====================================
# 4. ARABIC VOICE
# =====================================

async def make_voice(text):

    voice = edge_tts.Communicate(
        text,
        VOICE
    )

    await voice.save("voice.mp3")


# =====================================
# 5. CREATE SHORT VIDEO
# =====================================

def make_video(story):

    print("Creating Arabic voice...")

    asyncio.run(
        make_voice(story["story"])
    )

    audio = AudioFileClip("voice.mp3")

    duration = audio.duration

    scenes = story.get("scenes", [])

    if not isinstance(scenes, list) or not scenes:

        scenes = [
            "colorful cartoon village"
        ] * 5

    clips = []

    scene_duration = duration / len(scenes)

    try:

        for i, scene in enumerate(scenes):

            print(
                f"Preparing scene {i + 1}/{len(scenes)}"
            )

            path = download_image(
                str(scene),
                i + 1
            )

            clip = ImageClip(path).set_duration(
                scene_duration
            )

            scale = max(
                1080 / clip.w,
                1920 / clip.h
            )

            clip = clip.resize(scale)

            clip = clip.crop(
                x_center=clip.w / 2,
                y_center=clip.h / 2,
                width=1080,
                height=1920
            )

            clips.append(clip)

        video = concatenate_videoclips(
            clips,
            method="compose"
        )

        video = video.set_audio(audio)

        video.write_videofile(
            "video.mp4",
            fps=24,
            codec="libx264",
            audio_codec="aac",
            preset="ultrafast"
        )

        video.close()

    finally:

        audio.close()

        for clip in clips:

            clip.close()

    print("VIDEO CREATED SUCCESSFULLY!")


# =====================================
# 6. UPLOAD TO YOUTUBE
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
        ["#Shorts", "#قصص_أطفال"]
    )

    description = (
        story.get("description", story["story"])
        + "\n\n"
        + " ".join(hashtags)
    )

    tags = story.get(
        "tags",
        ["قصص أطفال", "قصص قصيرة"]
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
# 7. MAIN
# =====================================

if __name__ == "__main__":

    if not API_KEY:

        raise ValueError(
            "GEMINI_API_KEY is missing"
        )

    story = generate_story()

    make_video(story)

    upload_to_youtube(story)

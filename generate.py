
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
    AudioFileClip,
    VideoFileClip,
    concatenate_videoclips,
    vfx
)

from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from google.auth.exceptions import RefreshError
from googleapiclient.errors import HttpError


API_KEY = os.environ.get("GEMINI_API_KEY")
YOUTUBE_API_KEY = os.environ.get("YOUTUBE_API_KEY")
PIXABAY_API_KEY = os.environ.get("PIXABAY_API_KEY")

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
        "q": "قصص قصيرة حقائق غريبة معلومات",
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
أنت كاتب محترف لفيديوهات Shorts العربية.

هذه معلومات عن فيديوهات مشهورة:

{trends_text}

أنشئ محتوى أصلياً وجذاباً.

الشروط:
- لا تنسخ أي قصة أو فيديو.
- اختر موضوعاً يثير فضول الناس.
- نوّع المواضيع بين القصص والحقائق
  والغموض اللطيف والتاريخ والعلوم.
- اجعل المحتوى مناسباً للعائلات.
- تجنب العنف والمشاهد المخيفة.
- ابدأ بجملة تشد الانتباه.
- اجعل النهاية مفاجئة أو مفيدة.
- مدة الفيديو حوالي 60 ثانية.
- استعمل العربية الواضحة.
- اجعل كل مشهد قابلاً للبحث عنه كفيديو
  واقعي أو سينمائي في Pixabay.
- لا تكتب أسماء علامات تجارية أو شخصيات
  محمية بحقوق النشر.

أعد JSON فقط بهذا الشكل:

{{
"title": "عنوان جذاب",
"story": "نص القصة",
"description": "وصف الفيديو",
"hashtags": [
"#Shorts",
"#قصص_قصيرة",
"#معلومات"
],
"tags": [
"قصص قصيرة",
"معلومات",
"Shorts"
],
"scenes": [
"cinematic village aerial view",
"person walking in forest",
"beautiful mountain landscape",
"old house cinematic video",
"sunset cinematic landscape"
]
}}

اجعل scenes خمس عبارات بحث بالإنجليزية
تصف مشاهد متحركة مناسبة للقصة.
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

    for key in ["title", "story", "scenes"]:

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
        ["#Shorts", "#قصص_قصيرة"]
    )

    story.setdefault(
        "tags",
        ["قصص قصيرة", "معلومات"]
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
# 3. SEARCH AND DOWNLOAD PIXABAY VIDEOS
# =====================================

def download_video(query, number):

    if not PIXABAY_API_KEY:
        raise ValueError(
            "PIXABAY_API_KEY is missing."
        )

    os.makedirs("videos", exist_ok=True)

    cache_file = "pixabay_cache.json"

    try:

        with open(
            cache_file,
            "r",
            encoding="utf-8"
        ) as f:

            cache = json.load(f)

    except (FileNotFoundError, json.JSONDecodeError):

        cache = {}

    cache_key = str(query).lower().strip()

    cached = cache.get(cache_key)

    if (
        cached
        and time.time() - cached.get("time", 0) < 86400
    ):

        hits = cached.get("hits", [])

        print("Using cached Pixabay results.")

    else:

        print("Searching Pixabay:", query)

        response = requests.get(
            "https://pixabay.com/api/videos/",
            params={
                "key": PIXABAY_API_KEY,
                "q": query,
                "video_type": "all",
                "safesearch": "true",
                "min_height": 720,
                "per_page": 5,
                "order": "popular"
            },
            timeout=30
        )

        response.raise_for_status()

        hits = response.json().get("hits", [])

        cache[cache_key] = {
            "time": time.time(),
            "hits": hits
        }

        with open(
            cache_file,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                cache,
                f,
                ensure_ascii=False
            )

    if not hits:

        raise RuntimeError(
            f"No Pixabay video found for: {query}"
        )

    video_url = None

    for hit in hits:

        videos = hit.get("videos", {})

        video_url = (
            videos.get("medium", {}).get("url")
            or videos.get("small", {}).get("url")
            or videos.get("tiny", {}).get("url")
        )

        if video_url:
            break

    if not video_url:

        raise RuntimeError(
            "Pixabay returned no usable video URL."
        )

    path = f"videos/scene_{number}.mp4"

    print("Downloading video scene", number)

    video_response = requests.get(
        video_url,
        timeout=90
    )

    video_response.raise_for_status()

    with open(path, "wb") as f:

        f.write(video_response.content)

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
            "cinematic nature landscape"
        ] * 5

    clips = []
    source_clips = []

    scene_duration = duration / len(scenes)

    video = None

    try:

        for i, scene in enumerate(scenes):

            print(
                f"Preparing scene {i + 1}/{len(scenes)}"
            )

            path = download_video(
                str(scene),
                i + 1
            )

            source = VideoFileClip(path)

            source_clips.append(source)

            if source.duration < scene_duration:

                clip = source.fx(
                    vfx.loop,
                    duration=scene_duration
                )

            else:

                clip = source.subclip(
                    0,
                    scene_duration
                )

            clip = clip.set_audio(None)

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

            clip = clip.set_duration(
                scene_duration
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

        print("MOVING VIDEO CREATED SUCCESSFULLY!")

    finally:

        if video is not None:

            try:
                video.close()
            except Exception:
                pass

        for clip in clips:

            try:
                clip.close()
            except Exception:
                pass

        for source in source_clips:

            try:
                source.close()
            except Exception:
                pass

        audio.close()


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
        ["#Shorts", "#قصص_قصيرة"]
    )

    description = (
        story.get("description", story["story"])
        + "\n\n"
        + " ".join(hashtags)
        + "\n\nVideo clips: Pixabay"
    )

    tags = story.get(
        "tags",
        ["قصص قصيرة", "معلومات"]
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

    if not PIXABAY_API_KEY:

        raise ValueError(
            "PIXABAY_API_KEY is missing"
        )

    story = generate_story()

    make_video(story)

    upload_to_youtube(story)

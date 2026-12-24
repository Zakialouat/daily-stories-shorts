
import os
import json
import time
import asyncio
import urllib.request
import urllib.error
import requests
import edge_tts

from moviepy.editor import (
    ImageClip,
    AudioFileClip,
    concatenate_videoclips
)

API_KEY = os.environ.get("GEMINI_API_KEY")
MODEL = "gemini-3.5-flash-lite"
VOICE = "ar-MA-MounaNeural"


def generate_story():
    if not API_KEY:
        raise ValueError("GEMINI_API_KEY is missing")

    prompt = """
اكتب قصة غامضة ومشوقة باللغة العربية.
مناسبة لفيديو YouTube Shorts مدته حوالي 60 ثانية.
ابدأ بجملة قوية تجذب المشاهد.
اجعل القصة ممتعة ومترابطة.
لا تقدم قصة خيالية على أنها حقيقة.
اختم بسؤال يشجع المشاهد على التعليق.

أعد النتيجة بصيغة JSON فقط:
{
  "title": "عنوان القصة",
  "story": "نص القصة",
  "scenes": [
    "mysterious old house",
    "dark forest at night",
    "empty street at night",
    "mysterious door",
    "dark abandoned room"
  ]
}
اجعل scenes خمس عبارات بحث باللغة الإنجليزية.
"""

    url = (
        "https://generativelanguage.googleapis.com/"
        f"v1beta/models/{MODEL}:generateContent"
    )

    data = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json"
        }
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": API_KEY
        },
        method="POST"
    )

    result = None

    for attempt in range(4):
        try:
            print(f"Connecting to Gemini: attempt {attempt + 1}/4")

            with urllib.request.urlopen(req, timeout=90) as response:
                result = json.loads(
                    response.read().decode("utf-8")
                )

            break

        except urllib.error.HTTPError as error:
            print("Gemini HTTP error:", error.code)
            print(error.read().decode("utf-8"))

            if error.code not in (429, 500, 502, 503, 504):
                raise

            if attempt == 3:
                raise

            time.sleep(10 * (attempt + 1))

        except Exception:
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))

    if result is None:
        raise RuntimeError("Gemini did not return a result")

    story_text = result["candidates"][0]["content"]["parts"][0]["text"]
    story = json.loads(story_text)

    if not story.get("title") or not story.get("story"):
        raise ValueError("Story title or text is missing")

    os.makedirs("stories", exist_ok=True)

    with open("stories/latest.json", "w", encoding="utf-8") as file:
        json.dump(story, file, ensure_ascii=False, indent=2)

    print("Story generated:", story["title"])
    return story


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

    try:
        response = requests.get(
            url,
            params=params,
            timeout=30,
            headers={"User-Agent": "DailyStoriesBot/1.0"}
        )
        response.raise_for_status()

        pages = response.json().get("query", {}).get("pages", {})

        for page in pages.values():
            info = page.get("imageinfo", [{}])[0]
            image_url = info.get("thumburl") or info.get("url")

            if not image_url:
                continue

            image_response = requests.get(image_url, timeout=30)
            image_response.raise_for_status()

            path = f"image_{number}.jpg"

            with open(path, "wb") as file:
                file.write(image_response.content)

            print("Image downloaded:", path)
            return path

    except Exception as error:
        print("Image search error:", error)

    print("Using fallback image")

    fallback = f"https://picsum.photos/1080/1920?random={number}"
    response = requests.get(fallback, timeout=30)
    response.raise_for_status()

    path = f"image_{number}.jpg"

    with open(path, "wb") as file:
        file.write(response.content)

    return path


async def make_voice(text):
    voice = edge_tts.Communicate(text, VOICE)
    await voice.save("voice.mp3")


def make_video(story):
    print("Creating Arabic voice...")
    asyncio.run(make_voice(story["story"]))

    audio = AudioFileClip("voice.mp3")
    duration = audio.duration

    scenes = story.get("scenes", [])

    if not isinstance(scenes, list) or not scenes:
        scenes = ["mysterious dark forest"] * 5

    clips = []
    scene_duration = duration / len(scenes)

    for i, scene in enumerate(scenes):
        print(f"Preparing scene {i + 1}/{len(scenes)}")

        path = download_image(str(scene), i + 1)

        clip = ImageClip(path).set_duration(scene_duration)

        scale = max(1080 / clip.w, 1920 / clip.h)
        clip = clip.resize(scale)

        clip = clip.crop(
            x_center=clip.w / 2,
            y_center=clip.h / 2,
            width=1080,
            height=1920
        )

        clip = clip.resize(
            lambda t: 1 + 0.04 * t / scene_duration
        )

        clip = clip.crop(
            x_center=clip.w / 2,
            y_center=clip.h / 2,
            width=1080,
            height=1920
        )

        clips.append(clip)

    video = concatenate_videoclips(clips, method="compose")
    video = video.set_audio(audio)

    print("Rendering video...")

    video.write_videofile(
        "video.mp4",
        fps=24,
        codec="libx264",
        audio_codec="aac",
        preset="ultrafast"
    )

    audio.close()
    video.close()

    for clip in clips:
        clip.close()

    print("VIDEO CREATED SUCCESSFULLY!")


if __name__ == "__main__":
    story = generate_story()
    make_video(story)

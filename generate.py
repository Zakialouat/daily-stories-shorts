
import os
import json
import urllib.request
import urllib.parse
import asyncio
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
    prompt = """
اكتب قصة غامضة ومشوقة بالعربية لفيديو YouTube Shorts.
المدة حوالي 60 ثانية.
أعد JSON فقط بهذا الشكل:
{
 "title": "عنوان جذاب",
 "story": "القصة كاملة",
 "scenes": [
  "English visual search phrase 1",
  "English visual search phrase 2",
  "English visual search phrase 3",
  "English visual search phrase 4",
  "English visual search phrase 5"
 ]
}
اجعل القصة مترابطة وممتعة، ولا تقدم الخيال على أنه حقيقة.
اختم بسؤال للمشاهد.
"""

    url = (
        "https://generativelanguage.googleapis.com/"
        f"v1beta/models/{MODEL}:generateContent"
    )

    data = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json"}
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

    with urllib.request.urlopen(req, timeout=60) as response:
        result = json.loads(response.read().decode("utf-8"))

    story = json.loads(
        result["candidates"][0]["content"]["parts"][0]["text"]
    )

    os.makedirs("stories", exist_ok=True)
    with open("stories/latest.json", "w", encoding="utf-8") as f:
        json.dump(story, f, ensure_ascii=False, indent=2)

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
            url, params=params, timeout=30,
            headers={"User-Agent": "DailyStoriesBot/1.0"}
        )
        pages = response.json().get("query", {}).get("pages", {})

        for page in pages.values():
            info = page.get("imageinfo", [{}])[0]
            image_url = info.get("thumburl") or info.get("url")

            if image_url:
                image = requests.get(image_url, timeout=30)
                if image.status_code == 200:
                    path = f"image_{number}.jpg"
                    with open(path, "wb") as f:
                        f.write(image.content)
                    return path

    except Exception as error:
        print("Image search failed:", error)

    fallback = f"https://picsum.photos/1080/1920?random={number}"
    image = requests.get(fallback, timeout=30)
    path = f"image_{number}.jpg"

    with open(path, "wb") as f:
        f.write(image.content)

    return path


async def make_voice(text):
    voice = edge_tts.Communicate(text, VOICE)
    await voice.save("voice.mp3")


def make_video(story):
    asyncio.run(make_voice(story["story"]))

    audio = AudioFileClip("voice.mp3")
    total_duration = audio.duration
    scenes = story.get("scenes", [])

    if not scenes:
        scenes = ["mysterious dark forest"] * 5

    clips = []
    scene_duration = total_duration / len(scenes)

    for i, scene in enumerate(scenes):
        print("Downloading image", i + 1)
        path = download_image(scene, i + 1)

        clip = ImageClip(path).set_duration(scene_duration)

        scale = max(1080 / clip.w, 1920 / clip.h)
        clip = clip.resize(scale)

        clip = clip.resize(
            lambda t: 1 + 0.06 * t / scene_duration
        )

        clip = clip.crop(
            width=1080,
            height=1920,
            x_center=clip.w / 2,
            y_center=clip.h / 2
        )

        clips.append(clip)

    video = concatenate_videoclips(clips, method="compose")
    video = video.set_audio(audio)

    video.write_videofile(
        "video.mp4",
        fps=24,
        codec="libx264",
        audio_codec="aac"
    )

    audio.close()
    video.close()

    print("VIDEO CREATED SUCCESSFULLY!")


if __name__ == "__main__":
    if not API_KEY:
        raise ValueError("GEMINI_API_KEY is missing")

    story = generate_story()
    print("Story:", story["title"])
    make_video(story)

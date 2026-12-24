

import os
import json
import urllib.request

API_KEY = os.environ.get("GEMINI_API_KEY")

def generate_story():
    if not API_KEY:
        raise ValueError("GEMINI_API_KEY is missing")

    prompt = """
    اكتب قصة غامضة ومشوقة باللغة العربية،
    مناسبة لفيديو YouTube Shorts مدته 60 ثانية.
    أعد النتيجة بصيغة JSON فيها title و story.
    """

    url = (
        "https://generativelanguage.googleapis.com/"
        "v1beta/models/gemini-2.5-flash:generateContent?key=" + API_KEY
    )

    data = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json"}
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(request, timeout=60) as response:
        result = json.loads(response.read().decode("utf-8"))

    text = result["candidates"][0]["content"]["parts"][0]["text"]
    story = json.loads(text)

    os.makedirs("stories", exist_ok=True)

    with open("stories/latest.json", "w", encoding="utf-8") as file:
        json.dump(story, file, ensure_ascii=False, indent=2)

    print("Story generated successfully!")
    print(story["title"])

if __name__ == "__main__":
    generate_story()

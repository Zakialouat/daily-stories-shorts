
import os
import json
import urllib.request
import urllib.error

API_KEY = os.environ.get("GEMINI_API_KEY")
MODEL = "gemini-3.5-flash-lite"

def generate_story():
    if not API_KEY:
        raise ValueError("GEMINI_API_KEY is missing")

    prompt = """
    اكتب قصة غامضة ومشوقة باللغة العربية.
    مناسبة لفيديو YouTube Shorts مدته 60 ثانية.
    ابدأ بجملة قوية تجذب المشاهد.
    اجعل القصة ممتعة ومترابطة.
    لا تقدم قصة خيالية على أنها حقيقية.
    اختم بسؤال يشجع المشاهد على التعليق.

    أعد النتيجة بصيغة JSON فقط:
    {
      "title": "عنوان القصة",
      "story": "نص القصة"
    }
    """

    url = (
        "https://generativelanguage.googleapis.com/"
        f"v1beta/models/{MODEL}:generateContent"
    )

    data = {
        "contents": [
            {"parts": [{"text": prompt}]}
        ],
        "generationConfig": {
            "responseMimeType": "application/json"
        }
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(data).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": API_KEY
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))

        text = result["candidates"][0]["content"]["parts"][0]["text"]
        story = json.loads(text)

        if "title" not in story or "story" not in story:
            raise ValueError("The generated story is missing title or story")

        os.makedirs("stories", exist_ok=True)

        with open("stories/latest.json", "w", encoding="utf-8") as file:
            json.dump(story, file, ensure_ascii=False, indent=2)

        print("Story generated successfully!")
        print("Title:", story["title"])
        print("Story:", story["story"])

    except urllib.error.HTTPError as error:
        print("Gemini API error:", error.code)
        print(error.read().decode("utf-8"))
        raise

if __name__ == "__main__":
    generate_story()

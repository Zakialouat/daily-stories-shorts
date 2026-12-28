from pathlib import Path
from datetime import datetime, timezone
import json, os, uuid
import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "stories"
WEB = ROOT / "web"
DATA.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="AI Video Studio", version="0.1.0")
app.mount("/static", StaticFiles(directory=WEB), name="static")

class StoryRequest(BaseModel):
    idea: str = Field(min_length=8, max_length=1200)
    genre: str = Field(default="دراما وتشويق", max_length=80)
    target_minutes: int = Field(default=2, ge=1, le=10)

def generate_story(req: StoryRequest):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise HTTPException(503, "أضف GEMINI_API_KEY إلى إعدادات الخادم.")
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    prompt = f"""اكتب قصة سينمائية أصلية بالعربية الفصحى. الفكرة: {req.idea}
النوع: {req.genre}. المدة: {req.target_minutes} دقائق.
أعد JSON فقط بالمفاتيح: title, logline, style, characters, scenes.
characters قائمة بعناصر فيها id,name,appearance,voice,motivation.
scenes قائمة بعناصر فيها id,location,duration_seconds,visual_description,camera,dialogue,sound_design,image_prompt.
اجعل الشخصيات متسقة بصرياً بين المشاهد، والحوار طبيعياً، والتصاعد الدرامي واضحاً. image_prompt باللغة الإنجليزية وبأسلوب سينمائي واقعي. لا تضف markdown."""
    try:
        response = requests.post(url, headers={"x-goog-api-key": key, "Content-Type": "application/json"},
            json={"contents":[{"parts":[{"text":prompt}]}],
                  "generationConfig":{"responseMimeType":"application/json","temperature":0.75,"maxOutputTokens":8000}}, timeout=180)
        response.raise_for_status()
        raw = response.json()["candidates"][0]["content"]["parts"][0]["text"]
        story = json.loads(raw)
    except requests.RequestException as exc:
        raise HTTPException(502, f"تعذر الاتصال بخدمة كتابة القصة: {exc}") from exc
    except (KeyError, IndexError, ValueError) as exc:
        raise HTTPException(502, "أعاد نموذج الكتابة نتيجة غير صالحة.") from exc
    story.update({"id":str(uuid.uuid4()),"created_at":datetime.now(timezone.utc).isoformat(),
                  "status":"script_ready","production_stage":"story"})
    (DATA / (story["id"] + ".json")).write_text(json.dumps(story,ensure_ascii=False,indent=2),encoding="utf-8")
    return story

@app.get("/")
def home():
    return FileResponse(WEB / "index.html")

@app.get("/api/health")
def health():
    return {"status":"ok","service":"AI Video Studio","version":app.version}

@app.post("/api/stories")
def create_story(req: StoryRequest):
    return generate_story(req)

@app.get("/api/stories")
def list_stories():
    items=[]
    for path in sorted(DATA.glob("*.json"),key=lambda p:p.stat().st_mtime,reverse=True):
        try:
            s=json.loads(path.read_text(encoding="utf-8"))
            items.append({k:s.get(k) for k in ("id","title","logline","created_at","status")})
        except (OSError,ValueError):
            continue
    return {"items":items}

@app.get("/api/stories/{story_id}")
def get_story(story_id: str):
    path=DATA/(story_id+".json")
    if not path.exists():
        raise HTTPException(404,"القصة غير موجودة.")
    return json.loads(path.read_text(encoding="utf-8"))

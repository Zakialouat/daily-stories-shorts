# AI Video Studio

Tablet-first Arabic cinematic story production studio. The iPad is the control surface; generation runs on a server.

## Milestone 1
- Arabic RTL responsive dashboard
- Gemini story and screenplay generation
- Structured characters, scenes, dialogue, camera and visual prompts
- JSON story library
- FastAPI health endpoint and Dockerfile

## Run
Python 3.11+
```bash
cd studio
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Open http://localhost:8000.

Keep API keys on the server. Never put secrets in browser JavaScript or commit real keys.

## Planned pipeline
1. Story approval
2. Character bible and reference images
3. Scene image generation
4. Image-to-video with a remote ComfyUI GPU worker
5. Arabic dialogue, voice and sound design
6. Timeline assembly, subtitles and vertical export
7. Review, download and later social publishing

ComfyUI is intentionally separate from this lightweight web container because video models require GPU resources and model-specific workflows.

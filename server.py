"""
AI chatbot backend: assistant / coder / coach modes, reminders, image reading, video hook.
Runs on open-source models through Ollama, so it doesn't depend on any paid AI service.

Setup:
  pip install fastapi uvicorn httpx
  ollama pull qwen2.5-coder:7b      # text + coding
  ollama pull llama3.2-vision       # reads images
  uvicorn server:app --port 8000    # then open http://localhost:8000

Hosted AI (recommended for a live site): set AI_API_KEY, AI_MODEL, and AI_BASE_URL if not OpenRouter.
Local AI: leave AI_API_KEY unset and use Ollama (TEXT_MODEL, VISION_MODEL, OLLAMA_HOST).
Also: ALLOWED_ORIGINS (your site, e.g. https://yoursite.com), VIDEO_API_URL (optional)
"""
import os, re, time, sqlite3
from collections import defaultdict
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

OLLAMA = os.getenv("OLLAMA_HOST", "http://localhost:11434")
TEXT_MODEL = os.getenv("TEXT_MODEL", "qwen2.5-coder:7b")
VISION_MODEL = os.getenv("VISION_MODEL", "llama3.2-vision")
VIDEO_API_URL = os.getenv("VIDEO_API_URL")  # your video generator, expects {"prompt"} -> {"url"}
# Hosted AI: any OpenAI-compatible API (OpenRouter, OpenAI, Groq, Together...).
# If AI_API_KEY is set it is used instead of Ollama.
AI_BASE_URL = os.getenv("AI_BASE_URL", "https://openrouter.ai/api/v1")
AI_API_KEY = os.getenv("AI_API_KEY")
AI_MODEL = os.getenv("AI_MODEL")  # a model name from your provider

MODES = {
    "assistant": "You are a friendly, knowledgeable AI assistant. Be clear and concise.",
    "coder": "You are an expert software engineer. Write correct, clean, modern code in fenced "
             "blocks, explain briefly, flag bugs and edge cases, and ask questions only when essential.",
    "coach": "You are a supportive, practical coach (study, habits, fitness routines, career, "
             "productivity). Ask one good question at a time, turn goals into small concrete steps, "
             "check in on progress, and be encouraging but honest. You are not a doctor or therapist; "
             "for medical or mental-health crises, point to professional help.",
}
REMIND_RULE = ("If the user asks for a reminder, put this on its own line: "
               "[[REMIND|YYYY-MM-DDTHH:MM|what]] using the user's local time (it is now {now}), "
               "and confirm the reminder in plain words.")
REMIND_RE = re.compile(r"\[\[REMIND\|(\d{4}-\d{2}-\d{2}T\d{2}:\d{2})\|(.+?)\]\]")

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
                   allow_methods=["*"], allow_headers=["*"])
db = sqlite3.connect("bot.db", check_same_thread=False)
db.execute("create table if not exists reminders(id integer primary key, uid text, due text, "
           "text text, done int default 0)")
hits = defaultdict(list)


def limit(ip, n=20, per=60):
    t = time.time()
    hits[ip] = [x for x in hits[ip] if t - x < per]
    if len(hits[ip]) >= n:
        raise HTTPException(429, "Slow down a little.")
    hits[ip].append(t)


class Msg(BaseModel):
    role: str
    content: str
    images: list[str] = []  # base64, no "data:" prefix


class ChatIn(BaseModel):
    uid: str
    mode: str = "assistant"
    now: str  # user's local time, e.g. 2026-12-17T14:30
    messages: list[Msg]


async def ask(system, msgs, use_vision):
    async with httpx.AsyncClient(timeout=300) as c:
        if AI_API_KEY:  # hosted, OpenAI-compatible
            out = [{"role": "system", "content": system}]
            for m in msgs:
                imgs = m.get("images") or []
                parts = [{"type": "text", "text": m["content"]}] + [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + i}} for i in imgs]
                out.append({"role": m["role"], "content": parts if imgs else m["content"]})
            r = await c.post(f"{AI_BASE_URL}/chat/completions", json={"model": AI_MODEL, "messages": out},
                             headers={"Authorization": f"Bearer {AI_API_KEY}"})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        r = await c.post(f"{OLLAMA}/api/chat", json={
            "model": VISION_MODEL if use_vision else TEXT_MODEL,
            "messages": [{"role": "system", "content": system}] + msgs, "stream": False})
        r.raise_for_status()
        return r.json()["message"]["content"]


@app.get("/")
def index():
    return FileResponse("index.html")


@app.post("/api/chat")
async def chat(body: ChatIn, req: Request):
    limit(req.client.host)
    msgs = [m.model_dump() for m in body.messages[-20:]]
    for m in msgs[:-1]:
        m.pop("images")  # only the newest message keeps its images
    use_vision = bool(msgs[-1]["images"])
    if not use_vision:
        msgs[-1].pop("images")
    system = MODES.get(body.mode, MODES["assistant"]) + " " + REMIND_RULE.format(now=body.now)
    try:
        text = await ask(system, msgs, use_vision)
    except httpx.HTTPError as e:
        print("AI error:", repr(e))
        raise HTTPException(502, "The AI model is unavailable right now.")
    found = REMIND_RE.findall(text)
    for due, what in found:
        db.execute("insert into reminders(uid,due,text) values(?,?,?)", (body.uid, due, what.strip()))
    db.commit()
    return {"reply": REMIND_RE.sub("", text).strip(), "reminders_added": len(found)}


@app.get("/api/reminders")
def reminders(uid: str):
    rows = db.execute("select id,due,text from reminders where uid=? and done=0 order by due",
                      (uid,)).fetchall()
    return [{"id": i, "due": d, "text": t} for i, d, t in rows]


@app.delete("/api/reminders/{rid}")
def finish_reminder(rid: int, uid: str):
    db.execute("update reminders set done=1 where id=? and uid=?", (rid, uid))
    db.commit()
    return {"ok": True}


class VideoIn(BaseModel):
    prompt: str


@app.post("/api/video")
async def video(body: VideoIn, req: Request):
    limit(req.client.host, 3, 3600)
    if not VIDEO_API_URL:
        raise HTTPException(501, "Video generation isn't connected yet.")
    try:
        async with httpx.AsyncClient(timeout=900) as c:
            r = await c.post(VIDEO_API_URL, json={"prompt": body.prompt[:500]})
            r.raise_for_status()
    except httpx.HTTPError:
        raise HTTPException(502, "The video service failed.")
    return r.json()  # must contain {"url": "https://.../clip.mp4"}

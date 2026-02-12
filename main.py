import pathlib
import os
import sys
import json
import datetime
import re
from typing import Any, Literal
from uuid import uuid4

import httpx
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from basemodel import GenerateReplyRequest, GenerateReplyResponse

import logging
logger = logging.getLogger("uvicorn.error")
logger.setLevel(getattr(logging, os.environ.get("LOG_LEVEL", "INFO").upper(), logging.INFO))

ROOT_DIR = pathlib.Path(__file__).resolve().parent


def _ensure_llmadapter_on_path() -> None:
    llmadapter_path = ROOT_DIR / "llmadapter"
    if llmadapter_path.exists() and str(llmadapter_path) not in sys.path:
        sys.path.insert(0, str(llmadapter_path))


def _load_local_config() -> dict[str, Any]:
    config_path = ROOT_DIR / "config.yaml"
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


_LOCAL_CONFIG: dict[str, Any] | None = None
_LLM_ADAPTER: Any | None = None


async def _get_llm_adapter():
    global _LLM_ADAPTER
    if _LLM_ADAPTER is not None:
        return _LLM_ADAPTER

    _ensure_llmadapter_on_path()
    try:
        from llm_adapter import LLMAdapter
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Failed to import llmadapter: {e}")

    config_path = ROOT_DIR / "llmadapter" / "config.yaml"
    if not config_path.exists():
        raise HTTPException(status_code=500, detail="Missing llmadapter/config.yaml")

    _LLM_ADAPTER = LLMAdapter(config_path=str(config_path))
    return _LLM_ADAPTER


class DialogMessage(BaseModel):
    speaker: Literal["user", "talker"]
    text: str = Field(..., min_length=1)


class GenerateDialogRequest(BaseModel):
    nickname: str = Field(default="talker")
    scene: int = Field(default=1, ge=1, le=3)
    scenario_category: str = Field(default="Safe / Low Risk")
    scenario_code: str = Field(default="")
    language: Literal["zh", "en", "es", "pt", "ar"] = Field(default="zh")
    turns: int = Field(default=8, ge=2, le=40)
    quality: Literal["low", "medium", "high"] = Field(default="medium")
    talker_obedience: int = Field(default=60, ge=0, le=100)
    talker_hidden_goal: str = Field(default="Maintain emotional safety")
    user_intimacy_value: int = Field(default=60, ge=0, le=100)


class GenerateDialogResponse(BaseModel):
    dialogs: list[DialogMessage]
    raw: str


class AnalyzeChatRequest(BaseModel):
    nickname: str = Field(default="talker")
    scene: int = Field(default=1, ge=1, le=3)
    language: Literal["zh", "en"] = Field(default="zh")
    dialogs: list[DialogMessage] = Field(default_factory=list)
    quality: Literal["low", "medium", "high"] = Field(default="medium")


class AnalyzeChatResponse(BaseModel):
    analysis: str
    suggested_replies: list[str] = Field(default_factory=list)


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1)
    quality: Literal["low", "medium", "high"] = Field(default="low")


class TranslateResponse(BaseModel):
    translated: str


class SuggestRepliesRequest(BaseModel):
    nickname: str = Field(default="talker")
    scene: int = Field(default=1, ge=1, le=3)
    language: str = Field(default="en")
    dialogs: list[dict[str, Any]] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    reply_text: str = Field(..., min_length=1)
    useful: bool
    generate_reply_request: dict[str, Any] | None = None
    generate_reply_response: dict[str, Any] | None = None


app = FastAPI(title="ChatCoach Talker")

static_dir = ROOT_DIR / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
async def index():
    index_path = ROOT_DIR / "static" / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found")
    return FileResponse(str(index_path))


@app.get("/api/v1/personas")
async def list_personas():
    persona_path = ROOT_DIR / "persona.md"
    if not persona_path.exists():
        return []
    text = persona_path.read_text(encoding="utf-8")
    items: list[dict[str, Any]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cols = [c.strip() for c in s.strip("|").split("|")]
        if len(cols) < 4:
            continue
        if cols[0].lower() in ("id", "---:"):
            continue
        if cols[0].startswith("---"):
            continue
        try:
            pid = int(cols[0])
        except Exception:
            continue
        items.append({"id": pid, "code": cols[1], "name": cols[2], "category": cols[3]})
    return items


@app.post("/api/v1/llm/generate_dialog", response_model=GenerateDialogResponse)
async def generate_dialog(req: GenerateDialogRequest):
    adapter = await _get_llm_adapter()
    language_name_map = {
        "zh": "Chinese",
        "en": "English",
        "es": "Spanish",
        "pt": "Portuguese",
        "ar": "Arabic",
    }
    lang = language_name_map.get(req.language, "English")

    def intimacy_label_en(value: int) -> str:
        if value <= 20:
            return "stranger"
        if value <= 40:
            return "acquaintance"
        if value <= 60:
            return "friend"
        if value <= 80:
            return "intimate"
        return "bonded"

    talker_obedience = int(req.talker_obedience or 0)
    if talker_obedience < 0:
        talker_obedience = 0
    if talker_obedience > 100:
        talker_obedience = 100
    if talker_obedience <= 30:
        talker_obedience_description = "strongly deviates: avoid / deflect / brush off"
    elif talker_obedience <= 60:
        talker_obedience_description = "partially cooperates: tests user's intent"
    elif talker_obedience <= 90:
        talker_obedience_description = "mostly follows: has boundaries"
    else:
        talker_obedience_description = "highly obedient: teaching mode"

    scenario_codes: dict[str, str] = {
        "Safe / Low Risk": "situational_comment, light_humor, neutral_open_question, shared_experience_probe, empathetic_ack, pace_matching, soft_callback, curiosity_frame, observational_flirt, appreciation_without_hook, calm_presence, low_pressure_invite",
        "Balanced / Medium Risk": "playful_tease, direct_compliment, emotional_resonance, perspective_flip, value_signal, micro_challenge, assumptive_frame, story_snippet, flirt_with_escape, selective_vulnerability, energy_injection, forward_reference, curiosity_hook, consent_check_light",
        "Risky / High Reward": "sexual_hint, dominant_lead, strong_frame_control, bold_assumption, fast_escalation, taboo_play, polarity_push, emotional_spike, intimate_projection, scarcity_signal",
        "Recovery / Repair": "tension_release, boundary_respect, misstep_repair, emotional_deescalation, graceful_exit",
        "Negative / Anti-pattern": "validation_seeking, logical_interview, over_explaining, neediness_signal, performative_niceness",
    }
    codes = scenario_codes.get(req.scenario_category, scenario_codes["Safe / Low Risk"])
    codes_list = [c.strip() for c in codes.split(",") if c.strip()]
    selected_code = req.scenario_code.strip() if req.scenario_code else ""
    if selected_code not in codes_list:
        selected_code = codes_list[0] if codes_list else ""
    user_gender = "male"
    talker_gender = "female" if user_gender == "male" else "male"
    talker_hidden_goal = req.talker_hidden_goal.strip() if req.talker_hidden_goal else "Maintain emotional safety"
    user_intimacy_value = int(req.user_intimacy_value or 0)
    if user_intimacy_value < 0:
        user_intimacy_value = 0
    if user_intimacy_value > 100:
        user_intimacy_value = 100
    talker_boundary = intimacy_label_en(user_intimacy_value)

    bilingual_requirement = ""
    if req.language != "zh":
        bilingual_requirement = (
            "For EACH message text, output TWO lines:\n"
            f"- Line 1: natural, fluent {lang}.\n"
            "- Line 2: Chinese translation (meaning-accurate is enough).\n"
            "Do NOT mix languages on the same line.\n"
        )
    prompt = (
        "Generate a one-on-one chat between two roles: talker and user.\n"
        f"Scenario category: {req.scenario_category}.\n"
        f"Primary technique code to emphasize: {selected_code}.\n"
        f"Allowed codes list (choose from these): {codes}.\n"
        f"Language: {lang}.\n"
        f"Total turns (messages) about: {req.turns}.\n"
        f"User gender: {user_gender}.\n"
        f"Talker gender: {talker_gender}.\n"

        f"{bilingual_requirement}"

        # 【新增 1】talker 对场景的服从度
        f"Talker scene obedience level: {talker_obedience} ({talker_obedience_description}).\n"

        # 【新增 2】talker 的隐藏心理目标
        f"Talker hidden goal: {talker_hidden_goal}.\n"

        # 【新增 3】talker 的亲密边界
        f"Talker intimacy boundary level [stranger, acquaintance, friend, intimate, bonded]: {talker_boundary} ({user_intimacy_value}/100).\n"

        # 【新增 4】user 的任务定义
        "User's objective is to either:\n"
        "- gradually increase intimacy if possible, or\n"
        "- maintain intimacy without triggering resistance.\n"

        # 【新增 5】博弈规则（非常重要）
        "Interaction rules:\n"
        "- Talker does NOT have to fully follow the scene if user behavior feels mismatched.\n"
        "- If user pushes intimacy too fast beyond talker's boundary, talker should resist, deflect, or change topic.\n"
        "- If user uses appropriate techniques and pacing, talker may gradually open up.\n"
        "- Emotional reactions should feel human, not scripted.\n"

        # 结尾规则
        "Keep talker speaking the final message.\n"
        "Return ONLY a JSON array, each item has keys: speaker (talker|user) and text.\n"
        "Do not add any other text."

    )

    try:
        llm_resp = await adapter.generate(
            user_id="web",
            prompt=prompt,
            scene="chat",
            quality=req.quality,
        )
    except Exception as e:  # noqa: BLE001
        logger.exception("LLM generate_dialog failed")
        raise HTTPException(status_code=502, detail=str(e))

    raw = llm_resp.text.strip()
    dialogs: list[DialogMessage] = []
    try:
        import json
        import re

        candidate = raw
        fence_match = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
        if fence_match:
            candidate = fence_match.group(1).strip()
        else:
            start = raw.find("[")
            end = raw.rfind("]")
            if start != -1 and end != -1 and end > start:
                candidate = raw[start : end + 1].strip()

        data = json.loads(candidate)
        for item in data:
            speaker = item.get("speaker") or item.get("speakear") or item.get("role")
            if speaker not in ("user", "talker"):
                speaker = "user" if speaker == "user" else "talker"
            dialogs.append(DialogMessage(speaker=speaker, text=item.get("text", "")))
    except Exception:
        dialogs = []

    return GenerateDialogResponse(dialogs=dialogs, raw=raw)


@app.post("/api/v1/llm/analyze", response_model=AnalyzeChatResponse)
async def analyze_chat(req: AnalyzeChatRequest):
    return AnalyzeChatResponse(analysis="", suggested_replies=[])


@app.post("/api/v1/llm/translate_to_zh", response_model=TranslateResponse)
async def translate_to_zh(req: TranslateRequest):
    adapter = await _get_llm_adapter()
    prompt = (
        "Translate the following text into Chinese. Return ONLY the translated text.\n\n"
        f"TEXT:\n{req.text}"
    )

    llm_resp = await adapter.generate(
        user_id="web",
        prompt=prompt,
        scene="system",
        quality=req.quality,
    )
    return TranslateResponse(translated=llm_resp.text.strip())


@app.post("/api/v1/local/suggest_replies", response_model=GenerateReplyResponse)
async def suggest_replies_local(req: GenerateReplyRequest):
    global _LOCAL_CONFIG
    if _LOCAL_CONFIG is None:
        _LOCAL_CONFIG = _load_local_config()

    url = (((_LOCAL_CONFIG or {}).get("generate") or {}).get("url"))
    logger.info(f"url:{url}")
    if not url:
        raise HTTPException(status_code=500, detail="Missing generate.url in config.yaml")

    payload = req.model_dump()
    lang = (req.language or "").strip().lower()
    if lang and not lang.startswith("zh"):
        def _strip_zh(text: str) -> str | None:
            raw_lines = [s for s in re.split(r"\r?\n", text or "")]
            cleaned_lines: list[str] = []
            for line in raw_lines:
                line = (line or "").strip()
                if not line:
                    continue
                # Remove any CJK chars; keep the remaining part if it's still meaningful.
                line2 = re.sub(r"[\u4e00-\u9fff]+", "", line).strip()
                if line2 and any(ch.isalnum() for ch in line2):
                    cleaned_lines.append(line2)
            if cleaned_lines:
                return "\n".join(cleaned_lines)
            return None

        cleaned_dialogs: list[dict[str, Any]] = []
        for d in (payload.get("dialogs") or []):
            if not isinstance(d, dict):
                continue
            d2 = dict(d)
            if isinstance(d2.get("text"), str):
                cleaned = _strip_zh(d2["text"])
                if not cleaned:
                    continue
                d2["text"] = cleaned
            elif isinstance(d2.get("content"), str):
                cleaned = _strip_zh(d2["content"])
                if not cleaned:
                    continue
                d2["content"] = cleaned
            cleaned_dialogs.append(d2)
        payload["dialogs"] = cleaned_dialogs

    
    logger.info(f"dialogs:{payload.get('dialogs')}")
    logger.info(f"url:{url}")
    async with httpx.AsyncClient(timeout=120.0) as client:
        r = await client.post(url, json=payload)
    if r.status_code >= 400:
        raise HTTPException(status_code=502, detail=r.text)

    try:
        return GenerateReplyResponse.model_validate(r.json())
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Invalid response from local service: {e}")


@app.post("/api/v1/feedback")
async def feedback(req: FeedbackRequest):
    day = datetime.date.today().isoformat()
    log_dir = ROOT_DIR / "feedback_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"feedback_{day}.jsonl"

    record = {
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "useful": req.useful,
        "reply_text": req.reply_text,
        "generate_reply_request": req.generate_reply_request,
        "generate_reply_response": req.generate_reply_response,
    }

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {"ok": True, "path": str(path)}

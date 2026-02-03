from typing import Literal, List, Dict, Any, Optional
import os
import hashlib
from pydantic import BaseModel, Field


class GenerateReplyRequest(BaseModel):
    """Request model for the POST /api/v1/generate/reply endpoint."""

    user_id: str = Field(..., min_length=1, description="User identifier")
    target_id: str = Field(..., min_length=1, description="Target user identifier")
    conversation_id: str = Field(..., min_length=1, description="Conversation identifier")
    resource: Optional[str] = Field(
        default=None, description="Resource identifier (image_url or text content)"
    )
    resources: Optional[List[str]] = Field(
        default=[], description="Resource identifiers (image_url or text content)"
    )
    language: str = Field(default="en", description="Language code (en/ar/pt/es/zh-CN)")
    quality: Literal["cheap", "normal", "premium"] = Field(
        default="normal", description="Quality tier for LLM selection"
    )
    force_regenerate: bool = Field(
        default=False, description="Force regeneration even if cached"
    )
    dialogs: List[Dict[str, Any]] = Field(default=[], description="dialogs from screenshot")
    intimacy_value: int = Field(default=50, ge=0, le=100, description="the intimacy of user's setting")
    persona: str = Field(default="", description="user's persona")
    scene: int = Field(default=1, ge=1, le=3, description="scene")


class GenerateReplyResponse(BaseModel):
    """Response model for the POST /api/v1/generate/reply endpoint."""

    reply_text: str = Field(..., description="Generated reply text")
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Confidence score from 0 to 1"
    )
    intimacy_level_before: int = Field(
        ..., ge=1, le=5, description="Intimacy level before generation"
    )
    intimacy_level_after: int = Field(
        ..., ge=1, le=5, description="Intimacy level after generation"
    )
    model: str = Field(..., description="LLM model used")
    provider: str = Field(..., description="LLM provider used")
    cost_usd: float = Field(..., ge=0.0, description="Total cost in USD")
    fallback: bool = Field(
        default=False, description="Whether fallback response was used"
    )
    # sign: str = Field(..., description="Signature")

SIGN_KEY_PATH = os.path.join(os.path.dirname(__file__), "key.txt")

def load_sign_key() -> str | None:
    if not os.path.exists(SIGN_KEY_PATH):
        return None
    try:
        with open(SIGN_KEY_PATH, "r", encoding="utf-8") as f:
            value = f.read().strip()
            return value if value else None
    except OSError:
        return None
def build_sign(session_id: str) -> str | None:
    key = load_sign_key()
    if not key:
        return None
    raw = f"{session_id}ChatCoach{key}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()
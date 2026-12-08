"""
Thin FastAPI Webhook Wrapper for the Egyptian Grocery WhatsApp Agent.
Exposes /health, /webhook, /webhook/checkout/{session_id}, and /webhook/cancel/{session_id}.
"""

from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent import WhatsAppGroceryAgent
from src.order_tools import checkout_order, clear_cart, create_demo_session, ensure_session_exists

app = FastAPI(
    title="Egyptian Grocery WhatsApp Agent API",
    version="1.0.0",
    description="Deterministic PostgreSQL-backed WhatsApp grocery ordering webhook."
)


class WebhookRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Customer message in Arabic, Franco-Arab, or English")
    session_id: Optional[str] = Field(None, description="Existing UUID session_id (created automatically if omitted)")
    customer_name: str = Field("WhatsApp User", description="Customer display name for new sessions")
    model_name: str = Field("gemini-3.5-flash-lite", description="Target LLM model identifier")
    chat_history: List[Dict[str, str]] = Field(default_factory=list, description="Optional prior clean dialogue turns")


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/webhook")
def webhook(payload: WebhookRequest) -> Dict[str, Any]:
    session_id = (
        ensure_session_exists(payload.session_id, payload.customer_name)
        if payload.session_id
        else create_demo_session(payload.customer_name)
    )
    agent = WhatsAppGroceryAgent(model_name=payload.model_name, allow_provider_fallback=True)
    resp = agent.chat(
        user_message=payload.message,
        session_id=session_id,
        chat_history=payload.chat_history,
    )
    return {
        "session_id": resp.session_id,
        "reply": resp.text,
        "show_checkout_buttons": resp.show_checkout_buttons,
        "cart": resp.cart,
        "tool_calls": [
            {"name": tc.name, "arguments": tc.arguments, "latency_ms": tc.latency_ms}
            for tc in resp.tool_calls
        ],
        "latency_ms": resp.latency_ms,
        "llm_latency_ms": resp.llm_latency_ms,
        "search_latency_ms": resp.search_latency_ms,
        "total_tokens": resp.total_tokens,
        "cost_egp": resp.cost_egp,
        "model": resp.model,
        "error": resp.error,
    }


@app.post("/webhook/checkout/{session_id}")
def webhook_checkout(session_id: str) -> Dict[str, Any]:
    result = checkout_order(session_id)
    if not result.get("success"):
        raise HTTPException(status_code=400, detail=result.get("error", "Checkout failed"))
    return result


@app.post("/webhook/cancel/{session_id}")
def webhook_cancel(session_id: str) -> Dict[str, Any]:
    return clear_cart(session_id)

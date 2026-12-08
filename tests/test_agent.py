"""
Test WhatsAppGroceryAgent turn execution.
"""

import os
import sys
from pathlib import Path
import pytest
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
load_dotenv(dotenv_path=ROOT / ".env")

from src.agent import WhatsAppGroceryAgent
from src.order_tools import create_demo_session, clear_cart, get_cart

pytestmark = pytest.mark.integration

def test_agent_turn():
    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        pytest.skip("GROQ_API_KEY not set in environment/.env")

    session_id = create_demo_session("Agent Test Customer")
    clear_cart(session_id)
    print(f"Testing with session_id: {session_id}")

    agent = WhatsAppGroceryAgent(
        model_name="qwen/qwen3.8-27b",
        groq_api_key=groq_key
    )
    print(f"Agent initialized with model: {agent.model_name}, provider: {agent.provider}")

    # Test Turn 1: Add slang query
    user_msg = "عايز 2 لبن جهينة"
    print(f"\nUser: {user_msg}")
    resp = agent.chat(user_msg, session_id=session_id)
    print(f"Agent Reply: {resp.text}")
    print(f"Tools Executed: {[t.name for t in resp.tool_calls]}")
    for t in resp.tool_calls:
        print(f"  Tool {t.name}: args={t.arguments}")
    print(f"Latency: {resp.latency_ms} ms | Tokens: {resp.total_tokens} | Cost: {resp.cost_egp:.4f} EGP")
    print(f"Cart State: {resp.cart}")

    # Test Turn 2: Query cart / checkout
    user_msg2 = "معايا ايه في الكارت وحسابه كام؟"
    print(f"\nUser: {user_msg2}")
    resp2 = agent.chat(user_msg2, session_id=session_id, chat_history=[
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": resp.text}
    ])
    print(f"Agent Reply: {resp2.text}")
    print(f"Tools Executed: {[t.name for t in resp2.tool_calls]}")
    print(f"Cart State: {resp2.cart}")

    print("\n✅ AGENT TEST COMPLETED!")

if __name__ == "__main__":
    test_agent_turn()

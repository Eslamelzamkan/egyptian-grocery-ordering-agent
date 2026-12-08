"""
Fast, zero-DB, zero-network unit tests for core normalization, disambiguation gate,
mocked WhatsAppGroceryAgent loop, transient error fallback, and FastAPI webhook.
Run with: pytest -v
"""

import sys
import types as pytypes
from pathlib import Path
from types import SimpleNamespace
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.arabic_english_text_normalizer import normalize_text, normalize_and_expand_query
from src.agent import WhatsAppGroceryAgent, build_system_prompt
import src.order_tools as order_tools
import api as api_module


def test_arabic_and_franco_normalization():
    assert normalize_text("أَلْبَانُ جُهَيْنَةَ") == "البان جهينه"
    assert normalize_text("شيبســـى") == "شيبسي"
    assert normalize_and_expand_query("قوطة") == "طماطم"
    assert normalize_and_expand_query("2 3esh balady") == "2 عيش بلدي"
    assert normalize_and_expand_query("gehina laban") == "جهينه لبن"
    assert "بيبسي" in normalize_and_expand_query("كولا")
    assert "كوكاكولا" in normalize_and_expand_query("كوكاكولا")


def test_disambiguation_gate_unit(monkeypatch):
    class FakeEngine:
        def __init__(self, rows):
            self._rows = rows

        def search_products(self, query, limit=5):
            return self._rows

    class FakeCursor:
        def __init__(self, id_rows):
            self._id_rows = id_rows

        def execute(self, sql, params=None):
            pass

        def fetchall(self):
            return self._id_rows

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    class FakeConn:
        def __init__(self, id_rows):
            self._id_rows = id_rows

        def cursor(self):
            return FakeCursor(self._id_rows)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    def make_row(uid, name_ar, price, final_score, lex_score):
        return {
            "id": uid,
            "name_ar": name_ar,
            "name_en": name_ar,
            "size_en": "",
            "price": price,
            "final_score": final_score,
            "lexical_score": lex_score,
            "semantic_score": final_score,
            "sku_match": 0.0,
        }

    # Case 1: Single candidate -> can_auto_add True
    rows_single = [make_row("u1", "صلصة طماطم هاينز علبة", 22.0, 0.77, 0.65)]
    monkeypatch.setattr(order_tools, "get_search_engine", lambda: FakeEngine(rows_single))
    monkeypatch.setattr(order_tools, "_get_db_connection", lambda: FakeConn([("u1", 108)]))
    res1 = order_tools.search_catalog("صلصة هاينز", limit=5)
    assert res1.can_auto_add is True
    assert len(res1.candidates) == 1
    assert set(res1.candidates[0].keys()) == {"product_id", "name", "price", "final_score", "is_exact_match"}

    # Case 2: Multiple close candidates -> can_auto_add False
    rows_close = [
        make_row("u1", "بيض أحمر 30 بيضة", 150.0, 0.9898, 0.95),
        make_row("u2", "بيض أبيض 30 بيضة", 145.0, 0.9898, 0.95),
    ]
    monkeypatch.setattr(order_tools, "get_search_engine", lambda: FakeEngine(rows_close))
    monkeypatch.setattr(order_tools, "_get_db_connection", lambda: FakeConn([("u1", 1), ("u2", 2)]))
    res2 = order_tools.search_catalog("بيض", limit=5)
    assert res2.can_auto_add is False

    # Case 3: Clear winner margin >= 0.08, top score >= 0.80, < 2 exact matches -> can_auto_add True
    rows_margin = [
        make_row("u1", "بيبسي 6 كانز", 68.01, 0.95, 0.90),
        make_row("u2", "شويبس 6 كانز", 73.03, 0.60, 0.40),
    ]
    monkeypatch.setattr(order_tools, "get_search_engine", lambda: FakeEngine(rows_margin))
    monkeypatch.setattr(order_tools, "_get_db_connection", lambda: FakeConn([("u1", 243), ("u2", 1030)]))
    res3 = order_tools.search_catalog("بيبسي 6 كانز", limit=5)
    assert res3.can_auto_add is True


def test_system_prompt_rules_unit(monkeypatch):
    monkeypatch.setattr("src.order_tools.ensure_session_exists", lambda sid, name="WhatsApp User": sid)
    monkeypatch.setattr("src.order_tools.get_cart", lambda sid: {"session_id": sid, "items": [], "total_items": 0, "total_price": 0.0})
    # build_system_prompt imports get_cart into src.agent namespace
    monkeypatch.setattr("src.agent.get_cart", lambda sid: {"session_id": sid, "items": [], "total_items": 0, "total_price": 0.0})

    prompt = build_system_prompt("11111111-1111-1111-1111-111111111111")
    assert "NEVER tell the customer an item was added unless you actually executed `add_to_cart`" in prompt
    assert "Obey `can_auto_add` from `search_catalog` strictly. If `can_auto_add` is `false`, NEVER call `add_to_cart`" in prompt
    assert "لم يظهر فعلياً في نتيجة `search_catalog`" in prompt
    assert "عم شكشك" not in prompt


def test_agent_mocked_tool_loop_and_fallback(monkeypatch):
    sid = "11111111-1111-1111-1111-111111111111"
    cart_state = {"session_id": sid, "items": [], "total_items": 0, "total_price": 0.0}

    monkeypatch.setattr("src.agent.ensure_session_exists", lambda s, name="WhatsApp User": s)
    monkeypatch.setattr("src.agent.get_cart", lambda s: cart_state)

    def fake_search(query, limit=4):
        return order_tools.SearchCatalogResult(
            can_auto_add=True,
            candidates=[{"product_id": 108, "name": "صلصة طماطم هاينز علبة", "price": 22.01, "final_score": 0.92, "is_exact_match": True}],
        )

    def fake_add(session_id, product_id, qty=1):
        cart_state["items"] = [{"product_id": product_id, "product_name": "صلصة طماطم هاينز علبة", "qty": qty, "unit_price": 22.01, "subtotal": 44.02}]
        cart_state["total_items"] = qty
        cart_state["total_price"] = 44.02
        return {"success": True, "cart": cart_state}

    monkeypatch.setattr("src.agent.search_catalog", fake_search)
    monkeypatch.setattr("src.agent.add_to_cart", fake_add)
    monkeypatch.setattr("src.agent.get_last_search_traces", lambda: [])

    # Mock OpenAI-compatible path (fast, zero network)
    calls = {"n": 0}

    class FakeCompletions:
        def create(self, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                tc = SimpleNamespace(
                    id="call_1",
                    function=SimpleNamespace(name="search_catalog", arguments='{"query": "صلصة هاينز"}'),
                )
                return SimpleNamespace(
                    usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
                    choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))],
                )
            elif calls["n"] == 2:
                tc = SimpleNamespace(
                    id="call_2",
                    function=SimpleNamespace(name="add_to_cart", arguments='{"product_id": 108, "qty": 2}'),
                )
                return SimpleNamespace(
                    usage=SimpleNamespace(prompt_tokens=120, completion_tokens=20),
                    choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))],
                )
            return SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=140, completion_tokens=30),
                choices=[SimpleNamespace(message=SimpleNamespace(content="تم إضافة 2 صلصة هاينز، الإجمالي 44.02 ج.م.", tool_calls=None))],
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))

    agent = WhatsAppGroceryAgent(model_name="qwen/qwen3.8-27b", groq_api_key="test-key")
    resp = agent.chat("عايز 2 صلصة هاينز", session_id=sid)

    assert "44.02" in resp.text
    assert [t.name for t in resp.tool_calls] == ["search_catalog", "add_to_cart"]
    assert resp.cart["total_items"] == 2
    assert resp.total_tokens == 430

    # Test 504 fallback without sleeping
    monkeypatch.setattr("time.sleep", lambda s: None)

    class FailingCompletions:
        def create(self, **kwargs):
            raise RuntimeError("504 DEADLINE_EXCEEDED")

    class FailingOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FailingCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FailingOpenAI))
    err_resp = agent.chat("I need milk please", session_id=sid)
    assert err_resp.text == "Sorry, we're experiencing a brief connection issue. Could you please send that again?"
    assert "DEADLINE_EXCEEDED" in (err_resp.error or "")

    # Test cross-provider failover from Gemini 503 -> Groq when allow_provider_fallback=True
    from google import genai

    class FailingGeminiClient:
        def __init__(self, *args, **kwargs):
            self.models = self

        def generate_content(self, *args, **kwargs):
            raise RuntimeError("503 UNAVAILABLE")

    class RecoveringCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=80, completion_tokens=15),
                choices=[SimpleNamespace(message=SimpleNamespace(content="تحت أمرك، متاح لبن جهينة.", tool_calls=None))],
            )

    class RecoveringOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=RecoveringCompletions())

    monkeypatch.setattr(genai, "Client", FailingGeminiClient)
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=RecoveringOpenAI))

    failover_agent = WhatsAppGroceryAgent(
        model_name="gemini-3.5-flash-lite",
        gemini_api_key="gem-key",
        groq_api_key="groq-key",
        allow_provider_fallback=True,
    )
    fo_resp = failover_agent.chat("عايز لبن جهينة", session_id=sid)
    assert fo_resp.error is None
    assert fo_resp.model == "qwen/qwen3.8-27b"
    assert "لبن جهينة" in fo_resp.text


def test_fastapi_webhook_unit(monkeypatch):
    sid = "11111111-1111-1111-1111-111111111111"
    monkeypatch.setattr(api_module, "create_demo_session", lambda name="WhatsApp User": sid)
    monkeypatch.setattr(api_module, "ensure_session_exists", lambda s, name="WhatsApp User": s)

    class FakeAgent:
        def __init__(self, model_name="gemini-3.5-flash-lite", **kwargs):
            self.model_name = model_name

        def chat(self, user_message, session_id, chat_history=None):
            return SimpleNamespace(
                session_id=session_id,
                text="تحت أمرك يا فندم، تحب تطلب إيه؟",
                show_checkout_buttons=False,
                cart={"session_id": session_id, "items": [], "total_items": 0, "total_price": 0.0},
                tool_calls=[],
                latency_ms=12.5,
                llm_latency_ms=10.0,
                search_latency_ms=0.0,
                total_tokens=150,
                cost_egp=0.002,
                model=self.model_name,
                error=None,
            )

    monkeypatch.setattr(api_module, "WhatsAppGroceryAgent", FakeAgent)
    monkeypatch.setattr(
        api_module,
        "checkout_order",
        lambda s: {"success": True, "order_id": 42, "total_price": 44.02, "receipt": "OK"},
    )
    monkeypatch.setattr(
        api_module,
        "clear_cart",
        lambda s: {"success": True, "message": "Cart cleared successfully."},
    )

    client = TestClient(api_module.app)
    assert client.get("/health").json() == {"status": "ok"}

    wh = client.post("/webhook", json={"message": "أهلاً"})
    assert wh.status_code == 200
    body = wh.json()
    assert body["session_id"] == sid
    assert "تحت أمرك" in body["reply"]

    co = client.post(f"/webhook/checkout/{sid}")
    assert co.status_code == 200
    assert co.json()["order_id"] == 42

    cancel = client.post(f"/webhook/cancel/{sid}")
    assert cancel.status_code == 200
    assert cancel.json()["success"] is True

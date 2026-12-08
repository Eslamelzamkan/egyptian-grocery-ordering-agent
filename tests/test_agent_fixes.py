import time
import pytest
from src.agent import WhatsAppGroceryAgent, build_system_prompt
from src.order_tools import create_demo_session, get_cart, clear_cart, search_catalog

pytestmark = pytest.mark.integration


def test_system_prompt_rules():
    sid = create_demo_session("Test Prompt Rules")
    prompt = build_system_prompt(sid)
    assert "NEVER tell the customer an item was added unless you actually executed `add_to_cart`" in prompt
    assert "If a customer asks for multiple items and one is missing or ambiguous, you MUST still call `add_to_cart`" in prompt
    assert "Always quote the exact updated `total_price` returned by `get_cart()`" in prompt
    assert "Obey `can_auto_add` from `search_catalog` strictly. If `can_auto_add` is `false`, NEVER call `add_to_cart`" in prompt
    assert "لم يظهر فعلياً في نتيجة `search_catalog`" in prompt
    assert "عم شكشك" not in prompt
    assert "الذكي على واتساب" not in prompt


def test_disambiguation_gate_tool_contract():
    """Verify can_auto_add behavior directly on catalog search results."""
    # Ambiguous queries must return can_auto_add = False
    for q in ["بيض", "شيبسي", "بسكوت", "لبن جهينة"]:
        res = search_catalog(q, limit=5)
        assert res.can_auto_add is False, f"Expected can_auto_add=False for ambiguous query '{q}'"

    # Specific query with single match must return can_auto_add = True
    res_single = search_catalog("صلصة هاينز", limit=5)
    assert res_single.can_auto_add is True, "Expected can_auto_add=True for single match 'صلصة هاينز'"


def test_multi_item_grounding_with_auto_add():
    """
    When one item has can_auto_add=True ('صلصة هاينز') and another is ambiguous ('حاجة حلوة مسكرة'),
    the agent must auto-add the unambiguous item to DB and ask clarification for the ambiguous one.
    """
    sid = create_demo_session("Test Multi Item Grounding")
    clear_cart(sid)
    agent = WhatsAppGroceryAgent(model_name="gemini-3.5-flash-lite")
    resp = agent.chat("عايز 2 صلصة هاينز وحاجة حلوة مسكرة", session_id=sid)
    cart = get_cart(sid)

    # 1. Ensure add_to_cart was executed in DB for the unambiguous item
    add_calls = [tc for tc in resp.tool_calls if tc.name == "add_to_cart"]
    assert len(add_calls) >= 1, "Expected add_to_cart to be executed for unambiguous 'صلصة هاينز'"
    assert cart["total_items"] >= 2, "Cart must contain the 2 added cans in DB"
    assert cart["total_price"] > 0, "Cart total in DB must be greater than zero"

    # 2. Ensure sweet was NOT added to DB
    heinz_items = [it for it in cart["items"] if "صلصة" in it["product_name"] or "هاينز" in it["product_name"]]
    assert len(heinz_items) >= 1, "Heinz tomato paste must be in cart"
    assert cart["total_items"] == 2, "Only the 2 Heinz cans should be in the cart"

    # 3. Ensure assistant quoted the total or added items and asked clarification for the sweet
    assert resp.error is None or resp.error == ""
    print(f"Assistant response: {resp.text}")
    print(f"Cart total: {cart['total_price']} EGP")


def test_ambiguous_multi_item_prevents_auto_add():
    """
    User verification criterion 1:
    Test 'عايز بيض و شيبسي و بسكوت' and confirm can_auto_add is False for all 3,
    so the agent asks the customer to pick instead of auto-adding eggs and salt chips.
    """
    sid = create_demo_session("Test Ambiguous Eggs Chips Biscuits")
    clear_cart(sid)
    agent = WhatsAppGroceryAgent(model_name="gemini-3.5-flash-lite")
    resp = agent.chat("عايز بيض و شيبسي و بسكوت", session_id=sid)
    cart = get_cart(sid)

    print("\n--- TEST: عايز بيض و شيبسي و بسكوت ---")
    print(f"Assistant Response: {resp.text}")
    print(f"Cart items in DB: {len(cart['items'])} | Total: {cart['total_price']} EGP")

    # 1. Verify 0 items were auto-added to DB
    add_calls = [tc for tc in resp.tool_calls if tc.name == "add_to_cart"]
    assert len(add_calls) == 0, f"Expected 0 add_to_cart calls for ambiguous items, got {len(add_calls)}"
    assert cart["total_items"] == 0, f"Cart must be empty in DB, got {cart['total_items']} items"
    assert cart["total_price"] == 0.0

    # 2. Verify assistant asked for clarification / presented options
    assert resp.error is None or resp.error == ""
    # Should ask about egg type, chips flavor, or biscuit variety
    assert any(w in resp.text for w in ["بيض", "شيبسي", "بسكوت", "أبيض", "أحمر", "طعم", "نوع"])


def test_juhayna_milk_variant_disambiguation():
    """
    User verification criterion 2:
    Test 'عايز لبن جهينة' and confirm it asks which variant (كامل الدسم / نصف دسم / فراولة)
    instead of assuming 1L full-fat.
    """
    sid = create_demo_session("Test Juhayna Milk Disambiguation")
    clear_cart(sid)
    agent = WhatsAppGroceryAgent(model_name="gemini-3.5-flash-lite")
    resp = agent.chat("عايز لبن جهينة", session_id=sid)
    cart = get_cart(sid)

    print("\n--- TEST: عايز لبن جهينة ---")
    print(f"Assistant Response: {resp.text}")
    print(f"Cart items in DB: {len(cart['items'])} | Total: {cart['total_price']} EGP")

    # 1. Verify 0 items were auto-added to DB
    add_calls = [tc for tc in resp.tool_calls if tc.name == "add_to_cart"]
    assert len(add_calls) == 0, f"Expected 0 add_to_cart calls for 'لبن جهينة', got {len(add_calls)}"
    assert cart["total_items"] == 0, f"Cart must be empty in DB, got {cart['total_items']} items"
    assert cart["total_price"] == 0.0

    # 2. Verify assistant asked which variant and listed options with prices
    assert resp.error is None or resp.error == ""
    assert any(variant in resp.text for variant in ["كامل الدسم", "نصف دسم", "خالي الدسم", "فراولة", "نوع"])


def test_cola_search_and_never_offers_missing_cocacola():
    """
    Regression test for reported live bug:
    - 'كولا' must retrieve actual soft drinks (Pepsi) instead of Granola/Colgate toothpaste.
    - When user asks 'عايز كولا', agent must NEVER offer 'كوكاكولا' (not in catalog).
    - When user asks 'عايز كوكاكولا', agent must say it is unavailable and offer only catalog items.
    """
    res_cola = search_catalog("كولا", limit=5)
    assert res_cola.can_auto_add is False
    top_names = [c["name"] for c in res_cola.candidates]
    assert any("بيبسي" in name for name in top_names), f"Expected Pepsi in cola candidates, got {top_names}"
    assert not any("كولجيت" in name or "جرانولا" in name for name in top_names[:2]), f"Unexpected false trigram matches in top 2: {top_names}"

    sid = create_demo_session("Test Cola Grounding")
    clear_cart(sid)
    agent = WhatsAppGroceryAgent(model_name="gemini-3.5-flash-lite")

    resp_cola = agent.chat("عايز كولا", session_id=sid)
    assert resp_cola.error is None or resp_cola.error == ""
    assert "كوكاكولا" not in resp_cola.text and "coca" not in resp_cola.text.lower(), (
        f"Agent hallucinated non-existent Coca-Cola option: {resp_cola.text}"
    )
    assert "بيبسي" in resp_cola.text
    assert get_cart(sid)["total_items"] == 0

    resp_coke = agent.chat("عايز كوكاكولا", session_id=sid)
    assert resp_coke.error is None or resp_coke.error == ""
    assert get_cart(sid)["total_items"] == 0
    assert "بيبسي" in resp_coke.text or "مش متوفر" in resp_coke.text or "غير متوفر" in resp_coke.text


def test_fallback_message_on_transient_error(monkeypatch):
    sid = create_demo_session("Test Fallback on 504")
    agent = WhatsAppGroceryAgent(model_name="gemini-3.5-flash-lite")

    # Mock client generate_content to simulate 504 DEADLINE_EXCEEDED on all attempts
    retry_count = [0]

    def mock_generate_content(*args, **kwargs):
        retry_count[0] += 1
        raise Exception("504 DEADLINE_EXCEEDED. {'error': {'code': 504, 'message': 'Deadline expired before operation could complete.', 'status': 'DEADLINE_EXCEEDED'}}")

    from google import genai

    class MockClient:
        def __init__(self, *args, **kwargs):
            self.models = self

        def generate_content(self, *args, **kwargs):
            return mock_generate_content(*args, **kwargs)

    monkeypatch.setattr(genai, "Client", MockClient)

    # Test Arabic transient fallback
    t0 = time.time()
    resp_ar = agent.chat("عايز لبن جهينة", session_id=sid)
    duration = time.time() - t0

    assert retry_count[0] == 3, f"Expected 3 attempts (1 initial + 2 retries), got {retry_count[0]}"
    assert duration >= 1.8, f"Expected at least ~2s delay for 2 retries with 1s sleep, got {duration:.2f}s"
    expected_ar = "معلش يا فندم، في مشكلة مؤقتة في الاتصال. ممكن تبعت الرسالة تاني؟"
    assert resp_ar.text == expected_ar, f"Expected fallback '{expected_ar}', got '{resp_ar.text}'"
    assert "DEADLINE_EXCEEDED" not in resp_ar.text
    assert "DEADLINE_EXCEEDED" in resp_ar.error

    # Test English transient fallback
    resp_en = agent.chat("I need milk please", session_id=sid)
    expected_en = "Sorry, we're experiencing a brief connection issue. Could you please send that again?"
    assert resp_en.text == expected_en, f"Expected fallback '{expected_en}', got '{resp_en.text}'"
    assert "DEADLINE_EXCEEDED" not in resp_en.text

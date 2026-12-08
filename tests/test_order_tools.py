"""
End-to-end unit test for src/order_tools.py
"""

import os
import sys
from pathlib import Path
import pytest

# Ensure root is in sys.path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

pytestmark = pytest.mark.integration

from src.order_tools import (
    create_demo_session,
    search_catalog,
    add_to_cart,
    update_cart_item,
    remove_from_cart,
    get_cart,
    checkout_order,
    request_checkout,
    expire_stale_sessions,
    clear_cart,
    _get_db_connection
)

def test_order_tools_flow():
    print("=== Testing 1. search_catalog ===")
    results = search_catalog("لبن جهينة", limit=3)
    assert len(results) > 0, "search_catalog should return results"
    first = results[0]
    print(f"Top search result: id={first['product_id']}, name='{first['name']}', price={first['price']}, score={first['final_score']}, exact={first['is_exact_match']}")
    assert "product_id" in first
    assert "name" in first
    assert "price" in first
    assert "final_score" in first
    assert "is_exact_match" in first

    target_prod_id = first["product_id"]
    target_price = first["price"]

    session_id = create_demo_session("Order Tools Test")
    print(f"\n=== Created Session: {session_id} ===")

    # Clear any previous test data
    clear_cart(session_id)

    print("\n=== Testing 2. add_to_cart ===")
    res_add = add_to_cart(session_id, target_prod_id, qty=2)
    assert res_add["success"] is True
    cart = get_cart(session_id)
    print(f"Cart after adding 2 items: total_items={cart['total_items']}, total_price={cart['total_price']}")
    assert cart["total_items"] == 2
    assert abs(cart["total_price"] - (2 * target_price)) < 0.01

    print("\n=== Testing 3. update_cart_item (qty -> 4) ===")
    res_upd = update_cart_item(session_id, target_prod_id, new_qty=4)
    assert res_upd["success"] is True
    cart = get_cart(session_id)
    print(f"Cart after updating to 4: total_items={cart['total_items']}, total_price={cart['total_price']}")
    assert cart["total_items"] == 4
    assert abs(cart["total_price"] - (4 * target_price)) < 0.01

    print("\n=== Testing 4. remove_from_cart (qty=1 decrement) ===")
    res_dec = remove_from_cart(session_id, target_prod_id, qty=1)
    assert res_dec["success"] is True
    cart = get_cart(session_id)
    print(f"Cart after decrementing 1: total_items={cart['total_items']}, total_price={cart['total_price']}")
    assert cart["total_items"] == 3

    print("\n=== Testing 5. checkout_order ===")
    res_checkout = checkout_order(session_id)
    assert res_checkout["success"] is True
    print(f"Order #{res_checkout['order_id']} placed! Total: {res_checkout['total_price']} EGP")
    print("Receipt Preview:")
    print(res_checkout["receipt"])

    # Verify cart is now empty
    cart_after = get_cart(session_id)
    print(f"Cart after checkout: total_items={cart_after['total_items']}, total_price={cart_after['total_price']}")
    assert cart_after["total_items"] == 0
    assert cart_after["total_price"] == 0.0

    print("\n✅ BASIC ORDER TOOLS TESTS PASSED!")


def test_request_checkout_flow():
    print("\n=== Testing 6. request_checkout (2-step non-finalizing flow) ===")
    session_id = create_demo_session("2-Step Checkout Test")
    clear_cart(session_id)

    # Empty cart request
    req_empty = request_checkout(session_id)
    assert req_empty["status"] == "cart_empty"
    assert req_empty["show_checkout_buttons"] is False

    # Add items and request
    add_to_cart(session_id, 256, qty=2)
    req_ready = request_checkout(session_id)
    assert req_ready["status"] == "checkout_ready"
    assert req_ready["show_checkout_buttons"] is True
    assert req_ready["total_items"] == 2
    assert req_ready["total_price"] > 0

    # Ensure cart was NOT cleared by request_checkout
    cart_check = get_cart(session_id)
    assert cart_check["total_items"] == 2
    print(f"Verified: request_checkout prepared {req_ready['total_items']} items ({req_ready['total_price']:.2f} EGP) without clearing cart.")
    print("✅ REQUEST_CHECKOUT TEST PASSED!")


def test_expire_stale_sessions():
    print("\n=== Testing 7. expire_stale_sessions (Abandoned Session Expiration) ===")
    session_id = create_demo_session("Abandoned Cart Test")
    clear_cart(session_id)

    # Add items to cart
    add_to_cart(session_id, 256, qty=3)
    cart_before = get_cart(session_id)
    assert cart_before["total_items"] == 3
    print(f"Created session {session_id} with {cart_before['total_items']} items.")

    # Age session past 25 hours
    with _get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE demo_sessions 
                SET updated_at = NOW() - INTERVAL '25 hours' 
                WHERE session_id = %s::uuid;
            """, (session_id,))

    # Run atomic expiration with 24 hours threshold
    cleanup_res = expire_stale_sessions(timeout_hours=24)
    print(f"Expire result: {cleanup_res}")
    assert cleanup_res["success"] is True
    assert cleanup_res["expired_sessions_count"] >= 1
    assert cleanup_res["cleared_cart_items_count"] >= 1
    assert cleanup_res["cleared_units_count"] >= 3

    # Verify session status is 'expired'
    with _get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT status FROM demo_sessions WHERE session_id = %s::uuid;", (session_id,))
            status = cur.fetchone()[0]
            cur.execute("SELECT count(*) FROM demo_orders WHERE session_id = %s::uuid;", (session_id,))
            orders_count = cur.fetchone()[0]

    assert status == "expired", f"Expected status 'expired', got '{status}'"
    assert orders_count == 0, f"Expected 0 orders created, got {orders_count}"

    # Verify cart items deleted
    cart_after = get_cart(session_id)
    assert cart_after["total_items"] == 0
    print(f"Verified: session marked as '{status}', cart items cleared to 0, demo_orders count = {orders_count}.")
    print("✅ EXPIRE_STALE_SESSIONS TEST PASSED!")


def test_disambiguation_gate_logic():
    print("\n=== Testing 8. Disambiguation Gate in search_catalog ===")
    
    # 1. Ambiguous generic queries must have can_auto_add == False
    for q in ["بيض", "شيبسي", "بسكوت", "لبن جهينة"]:
        res = search_catalog(q, limit=5)
        print(f"Query '{q}': can_auto_add={res.can_auto_add}, candidates={len(res.candidates)}")
        assert res.can_auto_add is False, f"Query '{q}' has multiple variants and must NOT be auto-added!"
        assert len(res.candidates) > 1, f"Query '{q}' should have multiple candidates"

    # 2. Specific single-match query must have can_auto_add == True
    res_specific = search_catalog("صلصة هاينز", limit=5)
    print(f"Query 'صلصة هاينز': can_auto_add={res_specific.can_auto_add}, candidates={len(res_specific.candidates)}")
    assert res_specific.can_auto_add is True, "Single exact candidate 'صلصة هاينز' should have can_auto_add == True"
    print("✅ DISAMBIGUATION GATE TEST PASSED!")


if __name__ == "__main__":
    test_order_tools_flow()
    test_request_checkout_flow()
    test_expire_stale_sessions()
    test_disambiguation_gate_logic()

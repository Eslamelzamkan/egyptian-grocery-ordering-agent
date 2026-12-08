"""
Deterministic Agent Tools for WhatsApp Grocery Ordering.
Backed directly by PostgreSQL 18 and the Egyptian Grocery Hybrid Search pipeline.

All mathematical operations, pricing, and cart persistence are strictly calculated
by PostgreSQL to eliminate LLM hallucinations.
"""

import os
import sys
import json
import uuid
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
import psycopg

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

from src.arabic_english_text_normalizer import normalize_text
from src.hybrid_product_search_engine import HybridSearchEngine, require_db_url

_TRACE_LOCAL = threading.local()


def get_search_engine() -> HybridSearchEngine:
    """Returns warm thread-safe singleton HybridSearchEngine."""
    return HybridSearchEngine.get_instance(require_db_url())


def _set_last_search_traces(traces: List[Dict[str, Any]]) -> None:
    _TRACE_LOCAL.traces = traces


def get_last_search_traces() -> List[Dict[str, Any]]:
    """Returns thread-local inspector traces for the UI without bloating LLM tool output."""
    return list(getattr(_TRACE_LOCAL, "traces", []))


def _get_db_connection() -> psycopg.Connection:
    """Creates a psycopg connection to the PostgreSQL database."""
    return psycopg.connect(require_db_url(), autocommit=True)


def _format_display_name(name_ar: Optional[str], name_en: Optional[str], size_en: Optional[str], fallback: str = "") -> str:
    primary_name = (name_ar or name_en or fallback).strip()
    size_clean = (size_en or "").strip()
    if size_clean and size_clean.lower() not in primary_name.lower():
        return f"{primary_name} ({size_clean})"
    return primary_name


def _touch_session(cur: psycopg.Cursor, clean_id: str) -> None:
    cur.execute("UPDATE demo_sessions SET updated_at = NOW() WHERE session_id = %s::uuid;", (clean_id,))


def ensure_session_exists(session_id: str, customer_name: str = "WhatsApp User") -> str:
    """
    Ensures a valid session row exists in demo_sessions so foreign key constraints hold.
    Returns validated session_id string.
    """
    clean_id = str(uuid.UUID(str(session_id).strip()))
    with _get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO demo_sessions (session_id, customer_name, status, updated_at)
                VALUES (%s::uuid, %s, 'active', NOW())
                ON CONFLICT (session_id) 
                DO UPDATE SET updated_at = NOW();
            """, (clean_id, customer_name))
    return clean_id


def create_demo_session(customer_name: str = "WhatsApp User") -> str:
    """Creates a new unique demo session and returns its UUID string."""
    new_id = str(uuid.uuid4())
    return ensure_session_exists(new_id, customer_name)


class SearchCatalogResult(dict):
    """
    Structured dictionary return payload for search_catalog:
    {
        "can_auto_add": bool,
        "candidates": List[Dict[str, Any]]
    }
    Supports indexing and len() over candidates for backward compatibility with legacy tests.
    """
    def __getitem__(self, item):
        if isinstance(item, int):
            return self["candidates"][item]
        return super().__getitem__(item)

    def __getattr__(self, name):
        if name in self:
            return self[name]
        raise AttributeError(f"'SearchCatalogResult' object has no attribute '{name}'")

    def __len__(self):
        candidates = self.get("candidates")
        if candidates is not None:
            return len(candidates)
        return super().__len__()


def search_catalog(query: str, limit: int = 5) -> SearchCatalogResult:
    """
    Executes the Egyptian Grocery Hybrid Search pipeline.
    Returns structured payload with:
      - can_auto_add (bool): True ONLY if single match or clear winner margin.
      - candidates (list): strictly trimmed dicts with 5 fields to prevent token bloat:
        product_id (int), name, price, final_score, and is_exact_match.
    """
    if not query or not query.strip():
        _set_last_search_traces([])
        return SearchCatalogResult(can_auto_add=False, candidates=[])

    engine = get_search_engine()
    raw_results = engine.search_products(query.strip(), limit=limit)
    if not raw_results:
        _set_last_search_traces([])
        return SearchCatalogResult(can_auto_add=False, candidates=[])

    # Map database UUIDs to clean integer product_numeric_id for tool calling
    uuid_list = [item["id"] for item in raw_results]
    with _get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id::text, product_numeric_id 
                FROM products 
                WHERE id = ANY(%s::uuid[]);
            """, (uuid_list,))
            num_id_map = {row[0]: int(row[1]) for row in cur.fetchall()}

    norm_query = normalize_text(query)

    catalog_results = []
    rich_traces = []

    for item in raw_results:
        raw_uuid = str(item["id"])
        numeric_id = num_id_map.get(raw_uuid, 0)
        name_ar = (item.get("name_ar") or "").strip()
        name_en = (item.get("name_en") or "").strip()
        display_name = _format_display_name(name_ar, name_en, item.get("size_en"))

        price = float(item["price"]) if item.get("price") is not None else 0.0
        final_score = round(float(item.get("final_score", 0.0)), 4)
        lex_score = round(float(item.get("lexical_score", 0.0)), 4)
        sem_score = round(float(item.get("semantic_score", 0.0)), 4)

        # Exact match determination
        norm_ar = normalize_text(name_ar)
        norm_en = normalize_text(name_en)
        sku_match = item.get("sku_match", 0.0) == 1.0

        is_exact = (
            sku_match
            or (norm_query and (norm_query == norm_ar or norm_query == norm_en))
            or (final_score >= 0.92 and lex_score >= 0.85)
        )

        # Trimmed output for LLM context (< 8k tokens target)
        catalog_results.append({
            "product_id": numeric_id,
            "name": display_name,
            "price": price,
            "final_score": final_score,
            "is_exact_match": bool(is_exact)
        })

        # Retain detailed inspector metadata for UI debug
        rich_traces.append({
            "product_id": numeric_id,
            "uuid": raw_uuid,
            "name": display_name,
            "price": price,
            "final_score": final_score,
            "lexical_score": lex_score,
            "semantic_score": sem_score,
            "is_exact_match": bool(is_exact)
        })

    # Deterministic Disambiguation Gate
    # can_auto_add = True ONLY if:
    # 1. Exactly 1 candidate, OR
    # 2. candidates[0].final_score >= 0.80 AND (candidates[0].final_score - candidates[1].final_score >= 0.08)
    #    AND fewer than 2 candidates have is_exact_match == True.
    can_auto_add = False
    if len(catalog_results) == 1:
        can_auto_add = True
    elif len(catalog_results) > 1:
        score_0 = catalog_results[0].get("final_score", 0.0)
        score_1 = catalog_results[1].get("final_score", 0.0)
        exact_count = sum(1 for c in catalog_results if c.get("is_exact_match") is True)
        if score_0 >= 0.80 and (score_0 - score_1) >= 0.08 and exact_count < 2:
            can_auto_add = True
        else:
            can_auto_add = False

    _set_last_search_traces(rich_traces)
    return SearchCatalogResult(can_auto_add=can_auto_add, candidates=catalog_results)


def add_to_cart(session_id: str, product_id: int, qty: int = 1) -> Dict[str, Any]:
    """
    Atomic INSERT ... ON CONFLICT DO UPDATE into demo_cart_items.
    Validates product exists and is active, fetching name and price directly from PostgreSQL.
    """
    if qty <= 0:
        return {
            "success": False,
            "error": "Quantity must be greater than zero.",
            "cart": get_cart(session_id)
        }

    clean_id = ensure_session_exists(session_id)

    # Support integer numeric ID or fallback string UUID
    is_num = isinstance(product_id, int) or (isinstance(product_id, str) and product_id.isdigit())
    lookup_sql = """
        SELECT product_numeric_id, name_ar, name_en, size_en, price, is_active
        FROM products
        WHERE product_numeric_id = %s AND is_active = true;
    """ if is_num else """
        SELECT product_numeric_id, name_ar, name_en, size_en, price, is_active
        FROM products
        WHERE id = %s::uuid AND is_active = true;
    """
    lookup_param = int(product_id) if is_num else str(product_id)

    with _get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(lookup_sql, (lookup_param,))
            prod = cur.fetchone()

            if not prod:
                return {
                    "success": False,
                    "error": f"Product ID {product_id} not found or is currently inactive.",
                    "cart": get_cart(clean_id)
                }

            num_id, name_ar, name_en, size_en, price, _ = prod
            display_name = _format_display_name(name_ar, name_en, size_en, fallback=f"Product {num_id}")

            unit_price = float(price) if price is not None else 0.0
            stored_product_id = int(num_id)

            # Atomic insert / update into demo_cart_items
            cur.execute("""
                INSERT INTO demo_cart_items (session_id, product_id, product_name, qty, unit_price)
                VALUES (%s::uuid, %s, %s, %s, %s)
                ON CONFLICT (session_id, product_id)
                DO UPDATE SET 
                    qty = demo_cart_items.qty + EXCLUDED.qty,
                    unit_price = EXCLUDED.unit_price;
            """, (clean_id, stored_product_id, display_name, qty, unit_price))

            _touch_session(cur, clean_id)

    return {
        "success": True,
        "message": f"Added {qty}x '{display_name}' to cart.",
        "added_item": {
            "product_id": stored_product_id,
            "product_name": display_name,
            "qty": qty,
            "unit_price": unit_price
        },
        "cart": get_cart(clean_id)
    }


def update_cart_item(session_id: str, product_id: int, new_qty: int) -> Dict[str, Any]:
    """
    Sets the exact quantity for a product in the cart.
    Deletes the item from demo_cart_items if new_qty <= 0.
    """
    clean_id = ensure_session_exists(session_id)
    target_id = int(product_id)

    with _get_db_connection() as conn:
        with conn.cursor() as cur:
            if new_qty <= 0:
                cur.execute("""
                    DELETE FROM demo_cart_items 
                    WHERE session_id = %s::uuid AND product_id = %s;
                """, (clean_id, target_id))
                msg = f"Item {target_id} removed from cart."
            else:
                cur.execute("""
                    UPDATE demo_cart_items 
                    SET qty = %s 
                    WHERE session_id = %s::uuid AND product_id = %s;
                """, (new_qty, clean_id, target_id))
                if cur.rowcount == 0:
                    return {
                        "success": False,
                        "error": f"Item {target_id} was not found in cart.",
                        "cart": get_cart(clean_id)
                    }
                msg = f"Updated item {target_id} quantity to {new_qty}."

            _touch_session(cur, clean_id)

    return {
        "success": True,
        "message": msg,
        "cart": get_cart(clean_id)
    }


def remove_from_cart(session_id: str, product_id: int, qty: Optional[int] = None) -> Dict[str, Any]:
    """
    If qty is None, completely deletes the item.
    If qty is provided, decrements the quantity and deletes the row if qty <= 0.
    """
    clean_id = ensure_session_exists(session_id)
    target_id = int(product_id)

    with _get_db_connection() as conn:
        with conn.cursor() as cur:
            if qty is None:
                cur.execute("""
                    DELETE FROM demo_cart_items 
                    WHERE session_id = %s::uuid AND product_id = %s;
                """, (clean_id, target_id))
                msg = f"Completely removed product {target_id} from cart."
            else:
                if qty <= 0:
                    return {
                        "success": False,
                        "error": "Decrement quantity must be positive.",
                        "cart": get_cart(clean_id)
                    }
                cur.execute("""
                    UPDATE demo_cart_items 
                    SET qty = qty - %s 
                    WHERE session_id = %s::uuid AND product_id = %s;
                """, (qty, clean_id, target_id))
                # Delete if quantity fell to or below 0
                cur.execute("""
                    DELETE FROM demo_cart_items 
                    WHERE session_id = %s::uuid AND product_id = %s AND qty <= 0;
                """, (clean_id, target_id))
                msg = f"Decreased product {target_id} quantity by {qty}."

            _touch_session(cur, clean_id)

    return {
        "success": True,
        "message": msg,
        "cart": get_cart(clean_id)
    }


def get_cart(session_id: str) -> Dict[str, Any]:
    """
    Returns all current cart rows + SQL-calculated total_price and total_items.
    """
    clean_id = ensure_session_exists(session_id)

    with _get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT product_id, product_name, qty, unit_price, ROUND((qty * unit_price)::numeric, 2) AS subtotal
                FROM demo_cart_items
                WHERE session_id = %s::uuid
                ORDER BY product_name ASC;
            """, (clean_id,))
            rows = cur.fetchall()

            cur.execute("""
                SELECT 
                    COALESCE(SUM(qty), 0) AS total_items,
                    COALESCE(SUM(ROUND((qty * unit_price)::numeric, 2)), 0.0) AS total_price
                FROM demo_cart_items
                WHERE session_id = %s::uuid;
            """, (clean_id,))
            totals = cur.fetchone()

    items = []
    for r in rows:
        items.append({
            "product_id": int(r[0]),
            "product_name": str(r[1]),
            "qty": int(r[2]),
            "unit_price": float(r[3]),
            "subtotal": float(r[4])
        })

    total_items = int(totals[0]) if totals else 0
    total_price = float(totals[1]) if totals else 0.0

    return {
        "session_id": clean_id,
        "items": items,
        "total_items": total_items,
        "total_price": round(total_price, 2)
    }


def clear_cart(session_id: str) -> Dict[str, Any]:
    """Clears all items from the current cart without placing an order."""
    clean_id = ensure_session_exists(session_id)
    with _get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                DELETE FROM demo_cart_items WHERE session_id = %s::uuid;
            """, (clean_id,))
            _touch_session(cur, clean_id)
    return {
        "success": True,
        "message": "Cart cleared successfully.",
        "cart": get_cart(clean_id)
    }


def checkout_order(session_id: str) -> Dict[str, Any]:
    """
    Commits demo_cart_items into demo_orders in a single transaction,
    clears the cart, updates session status, and returns order_id + formatted receipt.
    """
    clean_id = ensure_session_exists(session_id)

    # Use a non-autocommit connection for atomic transaction
    with psycopg.connect(require_db_url(), autocommit=False) as conn:
        with conn.cursor() as cur:
            # Fetch cart items under transaction lock
            cur.execute("""
                SELECT product_id, product_name, qty, unit_price, ROUND((qty * unit_price)::numeric, 2) AS subtotal
                FROM demo_cart_items
                WHERE session_id = %s::uuid
                ORDER BY product_name ASC
                FOR UPDATE;
            """, (clean_id,))
            rows = cur.fetchall()

            if not rows:
                conn.rollback()
                return {
                    "success": False,
                    "error": "الكارت فاضي حالياً! ضيف منتجات الأول عشان تقدر تأكد الأوردر.",
                    "cart": get_cart(clean_id)
                }

            items = []
            total_price = 0.0
            receipt_lines = [
                "🧾 **فاتورة طلب البقالة الذكي**",
                "--------------------------------------"
            ]

            for r in rows:
                p_id, p_name, qty, unit_price, subtotal = r
                p_subtotal = float(subtotal)
                total_price += p_subtotal
                item_dict = {
                    "product_id": int(p_id),
                    "product_name": str(p_name),
                    "qty": int(qty),
                    "unit_price": float(unit_price),
                    "subtotal": p_subtotal
                }
                items.append(item_dict)
                receipt_lines.append(f"• {qty}x **{p_name}**: {p_subtotal:.2f} ج.م ({unit_price:.2f} ج.م للواحدة)")

            total_price = round(total_price, 2)
            receipt_lines.append("--------------------------------------")
            receipt_lines.append(f"💰 **المجموع الإجمالي: {total_price:.2f} جنيه مصري**")
            receipt_lines.append("🚚 التوصيل: جاري التجهيز للشحن خلال 30 دقيقة!")
            receipt_lines.append("شكراً لتسوقك معنا! 🛒✨")

            # Insert order into demo_orders
            cur.execute("""
                INSERT INTO demo_orders (session_id, total_price, items_json, created_at)
                VALUES (%s::uuid, %s, %s::jsonb, NOW())
                RETURNING order_id, created_at;
            """, (clean_id, total_price, json.dumps(items)))
            order_id, created_at = cur.fetchone()

            # Clear cart items
            cur.execute("""
                DELETE FROM demo_cart_items WHERE session_id = %s::uuid;
            """, (clean_id,))

            # Mark session status
            cur.execute("""
                UPDATE demo_sessions 
                SET status = 'completed', updated_at = NOW() 
                WHERE session_id = %s::uuid;
            """, (clean_id,))

            conn.commit()

    receipt_text = "\n".join(receipt_lines)

    return {
        "success": True,
        "order_id": order_id,
        "total_price": total_price,
        "total_items": sum(it["qty"] for it in items),
        "items": items,
        "receipt": receipt_text,
        "created_at": str(created_at)
    }


def request_checkout(session_id: str) -> Dict[str, Any]:
    """
    Prepares final cart summary and totals for the 2-step deterministic checkout flow.
    Does NOT place the order or clear the cart. Returns structured checkout readiness.
    """
    clean_id = ensure_session_exists(session_id)
    cart = get_cart(clean_id)
    if cart["total_items"] == 0:
        return {
            "status": "cart_empty",
            "message": "الكارت فاضي حالياً! ضيف منتجات الأول عشان تقدر تطلب.",
            "cart": cart,
            "show_checkout_buttons": False
        }

    return {
        "status": "checkout_ready",
        "message": f"تمام يا فندم! ده ملخص طلبك بإجمالي {cart['total_price']:.2f} ج.م. اضغط على 'تأكيد الأوردر' تحت عشان ننفذه فوراً 🛒",
        "total_price": cart["total_price"],
        "total_items": cart["total_items"],
        "items": cart["items"],
        "show_checkout_buttons": True
    }


def expire_stale_sessions(timeout_hours: Optional[int] = None) -> Dict[str, Any]:
    """
    Cleans up abandoned active sessions older than timeout_hours in a single atomic SQL CTE.
    Deletes matching rows from demo_cart_items and updates demo_sessions.status to 'expired'.
    Never creates rows in demo_orders.
    """
    if timeout_hours is None:
        try:
            timeout_hours = int(os.getenv("SESSION_TIMEOUT_HOURS", "24"))
        except (ValueError, TypeError):
            timeout_hours = 24

    with _get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                WITH stale_sessions AS (
                    UPDATE demo_sessions
                    SET status = 'expired',
                        updated_at = NOW()
                    WHERE status = 'active'
                      AND updated_at < NOW() - (%s || ' hours')::INTERVAL
                    RETURNING session_id
                ),
                deleted_cart AS (
                    DELETE FROM demo_cart_items
                    WHERE session_id IN (SELECT session_id FROM stale_sessions)
                    RETURNING session_id, product_id, qty
                )
                SELECT 
                    (SELECT COUNT(*) FROM stale_sessions) AS expired_sessions_count,
                    (SELECT COUNT(*) FROM deleted_cart) AS cleared_cart_items_count,
                    (SELECT COALESCE(SUM(qty), 0) FROM deleted_cart) AS cleared_units_count;
            """, (str(timeout_hours),))
            row = cur.fetchone()
            expired_sessions = int(row[0]) if row else 0
            cleared_items = int(row[1]) if row else 0
            cleared_units = int(row[2]) if row else 0

    return {
        "success": True,
        "timeout_hours": timeout_hours,
        "expired_sessions_count": expired_sessions,
        "cleared_cart_items_count": cleared_items,
        "cleared_units_count": cleared_units
    }


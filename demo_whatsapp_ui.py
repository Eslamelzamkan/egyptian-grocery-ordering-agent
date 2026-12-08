"""
WhatsApp Grocery Ordering Demo — Interactive Showcase.
Featuring real-time WhatsApp-style chat, hybrid web-database sync,
and detailed LLM tool execution / search score inspector.
"""

import os
import sys
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
from dotenv import load_dotenv

# Path setup
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

import streamlit as st
from src.agent import WhatsAppGroceryAgent, AgentResponse, ToolExecutionTrace
from src.order_tools import (
    create_demo_session,
    ensure_session_exists,
    get_cart,
    add_to_cart,
    update_cart_item,
    remove_from_cart,
    checkout_order,
    clear_cart,
    expire_stale_sessions
)

# ---------------------------------------------------------------------------
# Page Configuration & WhatsApp Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="WhatsApp Grocery Ordering — Smart Egy AI Demo",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    .cairo-text {
        font-family: 'Cairo', 'Segoe UI', Tahoma, sans-serif;
    }
    
    /* Top App Header */
    .app-header {
        background: linear-gradient(135deg, #075e54 0%, #128c7e 100%);
        color: #ffffff;
        padding: 16px 24px;
        border-radius: 12px;
        margin-bottom: 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 4px 12px rgba(7, 94, 84, 0.15);
    }
    .app-title {
        font-size: 22px;
        font-weight: 700;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .app-subtitle {
        font-size: 13px;
        opacity: 0.9;
        margin-top: 4px;
    }
    
    /* WhatsApp Chat Frame */
    div[data-testid="stChatMessage"] {
        padding: 10px 14px;
        border-radius: 12px;
        margin-bottom: 8px;
        font-family: 'Cairo', 'Segoe UI', Tahoma, sans-serif;
        direction: rtl;
        text-align: right;
    }
    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background-color: #ffffff !important;
        border: 1px solid #e2e8f0;
        border-radius: 12px 12px 2px 12px !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
        background-color: #dcf8c6 !important;
        border: 1px solid #c3e6cb;
        border-radius: 12px 12px 12px 2px !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    div[data-testid="stChatMessageContent"] {
        direction: rtl;
        text-align: right;
        font-family: 'Cairo', 'Segoe UI', Tahoma, sans-serif;
    }
    
    /* Live Cart Card */
    .cart-summary-box {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 16px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.03);
    }
    .cart-total-badge {
        font-size: 26px;
        font-weight: 800;
        color: #059669;
        font-family: 'Cairo', sans-serif;
    }
    
    /* Preset Button Strip */
    .preset-label {
        font-size: 12px;
        font-weight: 600;
        color: #475569;
        margin-bottom: 6px;
    }
    
    /* Inspector metric card */
    .metric-badge {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 10px 14px;
        text-align: center;
    }
    .metric-val {
        font-size: 17px;
        font-weight: 700;
        color: #0f172a;
    }
    .metric-sub {
        font-size: 11px;
        color: #64748b;
        margin-top: 2px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session & State Initialization
# ---------------------------------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = create_demo_session("Demo Customer")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {
            "role": "assistant",
            "content": "أهلاً بحضرتك، تحت أمرك. تحب تطلب إيه النهاردة؟",
            "time": datetime.now().strftime("%I:%M %p")
        }
    ]

if "last_trace" not in st.session_state:
    st.session_state.last_trace = None

# Ensure active session in DB
session_id = ensure_session_exists(st.session_state.session_id)

# Automatic abandoned-cart expiration on app initialization
if "stale_cleanup_info" not in st.session_state:
    try:
        cleanup_res = expire_stale_sessions()
        st.session_state.stale_cleanup_info = cleanup_res
    except Exception as e:
        st.session_state.stale_cleanup_info = {"error": str(e)}


# ---------------------------------------------------------------------------
# Sidebar: Model Config & Credentials
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Model & API Settings")

    available_models = [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash",
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-120b"
    ]

    selected_model = st.selectbox(
        "Select LLM Architecture:",
        options=available_models,
        index=0,
        help="Switch between Google Gemini models and Groq / OpenRouter models"
    )

    env_gemini_key = os.getenv("GEMINI_API_KEY", "")
    env_groq_key = os.getenv("GROQ_API_KEY", "")

    # API Key status
    st.markdown("#### 🔑 Provider Authentication")
    custom_gemini_key = None
    if "gemini" in selected_model.lower():
        if env_gemini_key:
            st.success("✅ GEMINI_API_KEY loaded from .env")
        else:
            custom_gemini_key = st.text_input("Enter GEMINI_API_KEY:", type="password")
            if custom_gemini_key:
                st.info("Using entered Gemini API key")
            else:
                st.warning("⚠️ No Gemini API key detected. Add it to .env or paste above.")
    else:
        if env_groq_key:
            st.success("✅ GROQ_API_KEY active from .env")
        else:
            st.warning("⚠️ GROQ_API_KEY missing in .env")

    st.markdown("---")
    st.markdown("#### 🔄 Session Control")
    st.code(f"Session ID:\n{session_id}", language="text")
    timeout_h = os.getenv("SESSION_TIMEOUT_HOURS", "24")
    st.caption(f"⏱️ Abandoned Cart Expiration: {timeout_h}h auto-timeout")
    if st.session_state.get("stale_cleanup_info") and "expired_sessions_count" in st.session_state.stale_cleanup_info:
        exp_cnt = st.session_state.stale_cleanup_info["expired_sessions_count"]
        clr_cnt = st.session_state.stale_cleanup_info.get("cleared_units_count", st.session_state.stale_cleanup_info["cleared_cart_items_count"])
        if exp_cnt > 0:
            st.caption(f"🧹 Startup cleanup: Expired {exp_cnt} stale sessions ({clr_cnt} units cleared)")

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("🗑️ Reset Chat", use_container_width=True):
            st.session_state.session_id = create_demo_session("Demo Customer")
            st.session_state.chat_history = [
                {
                    "role": "assistant",
                    "content": "أهلاً بحضرتك، تحت أمرك. تحب تطلب إيه النهاردة؟",
                    "time": datetime.now().strftime("%I:%M %p")
                }
            ]
            st.session_state.last_trace = None
            st.rerun()

    with col_btn2:
        if st.button("🧹 Clear Cart", use_container_width=True):
            clear_cart(session_id)
            st.success("Cart cleared!")
            st.rerun()

    st.markdown("---")
    st.markdown(
        """
        <div style="font-size: 11px; color: #64748b;">
        <b>egyptian-grocery-ordering-agent</b> WhatsApp Agent Demo<br>
        PostgreSQL 18.1 + pgvector (768d e5) + pg_trgm<br>
        Strict database math & transaction integrity.
        </div>
        """,
        unsafe_allow_html=True
    )


# ---------------------------------------------------------------------------
# Top Header Banner
# ---------------------------------------------------------------------------
st.markdown("""
<div class="app-header">
    <div>
        <div class="app-title">
            <span>🛒</span>
            <span>WhatsApp Grocery Ordering & Model Comparison</span>
        </div>
        <div class="app-subtitle">
            Egyptian Arabic / Franco-Arab / English Hybrid Grocery Agent backed by PostgreSQL 18 & Hybrid Vector Search
        </div>
    </div>
    <div style="text-align: right;">
        <span style="background: rgba(255,255,255,0.2); padding: 4px 10px; border-radius: 20px; font-size: 12px; font-weight: 600;">
            🟢 WhatsApp Live Sync
        </span>
    </div>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main Layout: 2 Columns
# ---------------------------------------------------------------------------
col_left, col_right = st.columns([5, 5], gap="large")


# ===========================================================================
# LEFT COLUMN: WhatsApp-Style Chat Interface
# ===========================================================================
with col_left:
    st.markdown("### 💬 WhatsApp Customer Service")

    # Quick Preset Buttons
    st.markdown("<div class='preset-label'>⚡ Quick Test Presets (Click to Send):</div>", unsafe_allow_html=True)
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        preset_1 = st.button("🥛 عايز 2 لبن جهينة وكيلو قوطة", use_container_width=True)
        preset_2 = st.button("🔄 شيل القوطة وخلي اللبن 3", use_container_width=True)
    with p_col2:
        preset_3 = st.button("🍞 2 3esh balady w 1 gebna", use_container_width=True)
        preset_4 = st.button("🧾 تمام أكد الأوردر", use_container_width=True)

    # Determine prompt to send
    preset_prompt = None
    if preset_1:
        preset_prompt = "عايز 2 لبن جهينة وكيلو قوطة"
    elif preset_2:
        preset_prompt = "شيل القوطة وخلي اللبن 3"
    elif preset_3:
        preset_prompt = "2 3esh balady w 1 gebna"
    elif preset_4:
        preset_prompt = "تمام أكد الأوردر"

    # Chat Scroll Area using Streamlit native components (Zero raw HTML leak bugs!)
    chat_box = st.container(height=520)

    # Fetch live cart for buttons
    cart_for_buttons = get_cart(session_id)
    total_cart_items = cart_for_buttons.get("total_items", 0)

    with chat_box:
        total_msgs = len(st.session_state.chat_history)
        for idx, msg in enumerate(st.session_state.chat_history):
            role = msg.get("role", "assistant")
            avatar = "👤" if role == "user" else "🛒"
            with st.chat_message(role, avatar=avatar):
                st.markdown(msg.get("content", ""))
                time_val = msg.get("time", "")
                author_name = "أنت" if role == "user" else "خدمة العملاء 🛒"
                if time_val:
                    st.caption(f"{time_val} • {author_name}")

                # If latest assistant message requests 2-step checkout confirmation
                is_latest_assistant = (idx == total_msgs - 1 and role == "assistant")
                if is_latest_assistant and msg.get("show_checkout_buttons", False) and total_cart_items > 0:
                    st.divider()
                    st.caption("🛒 **تأكيد الطلب السريع (0 LLM Calls • 0.00 EGP):**")
                    btn_c1, btn_c2, btn_c3 = st.columns(3)
                    with btn_c1:
                        if st.button("✅ تأكيد الأوردر", key="btn_wa_confirm_checkout", use_container_width=True, type="primary"):
                            t_click0 = time.time()
                            res_co = checkout_order(session_id)
                            lat_ms = (time.time() - t_click0) * 1000.0
                            if res_co["success"]:
                                msg["show_checkout_buttons"] = False
                                st.session_state.chat_history.append({
                                    "role": "assistant",
                                    "content": res_co["receipt"],
                                    "time": datetime.now().strftime("%I:%M %p"),
                                    "show_checkout_buttons": False
                                })
                                st.session_state.last_trace = AgentResponse(
                                    text=f"تم تأكيد الأوردر #{res_co['order_id']} فوراً عبر PostgreSQL (0 LLM Calls)",
                                    session_id=session_id,
                                    tool_calls=[
                                        ToolExecutionTrace(
                                            name="checkout_order",
                                            arguments={"session_id": session_id},
                                            result=res_co,
                                            latency_ms=round(lat_ms, 2)
                                        )
                                    ],
                                    latency_ms=round(lat_ms, 2),
                                    llm_latency_ms=0.0,
                                    search_latency_ms=0.0,
                                    prompt_tokens=0,
                                    completion_tokens=0,
                                    total_tokens=0,
                                    cost_usd=0.0,
                                    cost_egp=0.0,
                                    cart=get_cart(session_id),
                                    model="PostgreSQL Direct (0 LLM Calls)"
                                )
                                st.balloons()
                                st.rerun()
                    with btn_c2:
                        if st.button("✏️ تعديل السلة", key="btn_wa_edit_cart", use_container_width=True):
                            msg["show_checkout_buttons"] = False
                            st.session_state.chat_history.append({
                                "role": "assistant",
                                "content": "تمام يا فندم، اتفضل عدل في السلة براحتك بالكتابة هنا أو من أزرار التحكم على اليمين 🛒",
                                "time": datetime.now().strftime("%I:%M %p"),
                                "show_checkout_buttons": False
                            })
                            st.rerun()
                    with btn_c3:
                        if st.button("❌ إلغاء الأوردر", key="btn_wa_cancel_cart", use_container_width=True):
                            t_click0 = time.time()
                            clear_cart(session_id)
                            lat_ms = (time.time() - t_click0) * 1000.0
                            msg["show_checkout_buttons"] = False
                            st.session_state.chat_history.append({
                                "role": "assistant",
                                "content": "تم إلغاء الأوردر وتفريغ السلة بالكامل يا فندم (0.00 ج.م). تحب تطلب أي حاجة تانية؟ 🛒",
                                "time": datetime.now().strftime("%I:%M %p"),
                                "show_checkout_buttons": False
                            })
                            st.session_state.last_trace = AgentResponse(
                                text="تم تفريغ السلة وإلغاء الأوردر مباشرة في PostgreSQL (0 LLM Calls)",
                                session_id=session_id,
                                tool_calls=[
                                    ToolExecutionTrace(
                                        name="clear_cart",
                                        arguments={"session_id": session_id},
                                        result={"success": True, "cleared": True},
                                        latency_ms=round(lat_ms, 2)
                                    )
                                ],
                                latency_ms=round(lat_ms, 2),
                                llm_latency_ms=0.0,
                                search_latency_ms=0.0,
                                prompt_tokens=0,
                                completion_tokens=0,
                                total_tokens=0,
                                cost_usd=0.0,
                                cost_egp=0.0,
                                cart=get_cart(session_id),
                                model="PostgreSQL Direct (0 LLM Calls)"
                            )
                            st.rerun()

    # Chat Input
    user_input = st.chat_input("اكتب رسالتك لخدمة العملاء (مصري، فرانكو، أو English)...")

    active_prompt = preset_prompt or user_input

    if active_prompt:
        # Add user message to UI immediately
        now_time = datetime.now().strftime("%I:%M %p")
        st.session_state.chat_history.append({
            "role": "user",
            "content": active_prompt,
            "time": now_time
        })

        # Initialize Agent
        gemini_key = custom_gemini_key or env_gemini_key
        agent = WhatsAppGroceryAgent(
            model_name=selected_model,
            gemini_api_key=gemini_key if gemini_key else None,
            groq_api_key=env_groq_key if env_groq_key else None,
            allow_provider_fallback=True,
        )

        # Build clean history for agent
        history_for_agent = []
        for h in st.session_state.chat_history[:-1]:
            role_map = "user" if h["role"] == "user" else "assistant"
            history_for_agent.append({"role": role_map, "content": h["content"]})

        with st.spinner("جاري مراجعة السوبرماركت وتجهيز الرد..."):
            resp: AgentResponse = agent.chat(
                user_message=active_prompt,
                session_id=session_id,
                chat_history=history_for_agent
            )

        # Store response and trace
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": resp.text,
            "time": datetime.now().strftime("%I:%M %p"),
            "show_checkout_buttons": getattr(resp, "show_checkout_buttons", False)
        })
        st.session_state.last_trace = resp
        st.rerun()


# ===========================================================================
# RIGHT COLUMN: Live Database Cart & Debug Inspector
# ===========================================================================
with col_right:
    st.markdown("### 🛒 Live PostgreSQL Cart & Sync")

    # Fetch live cart from database
    current_cart = get_cart(session_id)
    items = current_cart["items"]
    total_price = current_cart["total_price"]
    total_items = current_cart["total_items"]

    # Cart Summary Banner
    st.markdown(f"""
    <div class="cart-summary-box">
        <div style="display: flex; justify-content: space-between; align-items: baseline;">
            <div>
                <span style="font-size: 13px; color: #64748b; font-weight: 600;">قيمة الكارت الحالية:</span>
                <div class="cart-total-badge">{total_price:.2f} ج.م</div>
            </div>
            <div style="text-align: right;">
                <span style="font-size: 12px; color: #64748b;">إجمالي الأصناف:</span>
                <div style="font-size: 18px; font-weight: 700; color: #1e293b;">{total_items} منتج</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Cart Items Table with Direct Database Mutation Buttons (+ / - / Remove)
    if items:
        st.markdown("#### 📦 محتويات الكارت (Direct Database Sync):")
        for idx, item in enumerate(items):
            pid = item["product_id"]
            pname = item["product_name"]
            qty = item["qty"]
            uprice = item["unit_price"]
            subtot = item["subtotal"]

            c1, c2, c3, c4 = st.columns([5, 2, 2, 1])
            with c1:
                st.markdown(f"<div style='font-family: Cairo; font-weight: 600; font-size: 14px;'>{pname}</div>"
                            f"<div style='font-size: 11px; color: #64748b;'>{uprice:.2f} ج.م للواحدة</div>",
                            unsafe_allow_html=True)
            with c2:
                # Direct decrement button
                if st.button("➖", key=f"dec_{pid}_{idx}", help="Decrease quantity by 1 in DB"):
                    remove_from_cart(session_id, pid, qty=1)
                    st.rerun()
            with c3:
                # Direct increment button
                if st.button(f"➕ ({qty})", key=f"inc_{pid}_{idx}", help="Increase quantity by 1 in DB"):
                    add_to_cart(session_id, pid, qty=1)
                    st.rerun()
            with c4:
                # Direct delete button
                if st.button("🗑️", key=f"del_{pid}_{idx}", help="Remove product from DB"):
                    remove_from_cart(session_id, pid)
                    st.rerun()
            st.divider()

        # Direct Checkout button
        if st.button("✅ تأكيد الأوردر الآن (Checkout via DB)", type="primary", use_container_width=True):
            res_co = checkout_order(session_id)
            if res_co["success"]:
                st.balloons()
                st.success(f"تم تسجيل الأوردر بنجاح! رقم الطلب: #{res_co['order_id']} بإجمالي {res_co['total_price']:.2f} ج.م")
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": f"تم تأكيد الأوردر رقم #{res_co['order_id']} مباشرة من لوحة التحكم! شكراً لحضرتك 🛒",
                    "time": datetime.now().strftime("%I:%M %p")
                })
                time.sleep(1)
                st.rerun()
    else:
        st.info("🛒 السلة فارغة حالياً في قاعدة البيانات. اكتب طلبك لإضافة الأصناف!")

    st.markdown("---")

    # -----------------------------------------------------------------------
    # Tool Call, Latency & Search Inspector
    # -----------------------------------------------------------------------
    st.markdown("### 🔍 Tool Call & Hybrid Search Trace")

    last_trace: Optional[AgentResponse] = st.session_state.last_trace

    if last_trace:
        # Metrics Row
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f"""
            <div class="metric-badge">
                <div class="metric-val">{last_trace.latency_ms:.0f} ms</div>
                <div class="metric-sub">Total ({last_trace.llm_latency_ms:.0f}ms LLM | {last_trace.search_latency_ms:.0f}ms Search)</div>
            </div>
            """, unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div class="metric-badge">
                <div class="metric-val">{last_trace.total_tokens}</div>
                <div class="metric-sub">Tokens ({last_trace.prompt_tokens} in | {last_trace.completion_tokens} out)</div>
            </div>
            """, unsafe_allow_html=True)
        with m3:
            st.markdown(f"""
            <div class="metric-badge">
                <div class="metric-val">{last_trace.cost_egp:.4f} ج.م</div>
                <div class="metric-sub">Cost (EGP)</div>
            </div>
            """, unsafe_allow_html=True)
        with m4:
            st.markdown(f"""
            <div class="metric-badge">
                <div class="metric-val">${last_trace.cost_usd:.5f}</div>
                <div class="metric-sub">Cost (USD)</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Executed Tool Calls Expander
        with st.expander(f"🛠️ Executed Tool Calls ({len(last_trace.tool_calls)})", expanded=True):
            if last_trace.tool_calls:
                for idx, tc in enumerate(last_trace.tool_calls, 1):
                    st.markdown(f"**{idx}. `{tc.name}`** — *{tc.latency_ms:.1f} ms*")
                    st.json({"arguments": tc.arguments, "result": tc.result}, expanded=False)
            else:
                st.write("No tools were called in the last turn.")

        # Hybrid Search Scoring Expander
        with st.expander(f"📊 Hybrid Search Ranking Scores ({len(last_trace.search_traces)} Candidates)", expanded=True):
            if last_trace.search_traces:
                for idx, st_item in enumerate(last_trace.search_traces, 1):
                    is_exact = st_item.get("is_exact_match", False)
                    badge = "🎯 EXACT MATCH" if is_exact else "⚡ HYBRID CANDIDATE"
                    st.markdown(f"""
                    **{idx}. {st_item.get('name')}** (ID: `{st_item.get('product_id')}`) — `{badge}`
                    - **Final Score:** `{st_item.get('final_score')}` | **Lexical:** `{st_item.get('lexical_score')}` | **Semantic:** `{st_item.get('semantic_score')}`
                    - **Price:** `{st_item.get('price')} EGP`
                    """)
            else:
                st.write("No catalog search executed in the last turn.")

        if last_trace.model and last_trace.model != selected_model:
            st.caption(f"⚡ Auto-failover active: served by `{last_trace.model}`")

        if last_trace.error:
            st.error(f"Last Turn Error: {last_trace.error}")

    else:
        st.markdown("""
        <div style="background: #f8fafc; border: 1px dashed #cbd5e1; border-radius: 8px; padding: 24px; text-align: center; color: #64748b; font-size: 13px;">
            ابدأ المحادثة أو اضغط على أي زر تجربة سريعة عشان تشوف تفاصيل استدعاء الأدوات، درجات البحث الهجين، وزمن الاستجابة والتكلفة هنا!
        </div>
        """, unsafe_allow_html=True)

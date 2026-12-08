"""
Provider-Agnostic WhatsApp Grocery Agent.
Optimized for ultra-low token usage (< 8k tokens per 10-turn order) and fast latency (< 2-3s).
Supports Google Gemini (`google-genai` SDK) and OpenAI-compatible endpoints (Groq, OpenRouter).
"""

import os
import sys
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

from src.order_tools import (
    search_catalog,
    add_to_cart,
    update_cart_item,
    remove_from_cart,
    get_cart,
    request_checkout,
    ensure_session_exists,
    get_last_search_traces,
)

EGP_PER_USD = 50.0

MODEL_PRICING = {
    "gemini-3.1-flash-lite": {"input": 0.075, "output": 0.30},
    "gemini-3.5-flash-lite": {"input": 0.075, "output": 0.30},
    "gemini-3.8-flash": {"input": 0.10, "output": 0.40},
    "gemini-2.5-flash": {"input": 0.15, "output": 0.60},
    "gemini-2.5-flash-lite": {"input": 0.075, "output": 0.30},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
    "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
    "qwen/qwen3.8-27b": {"input": 0.20, "output": 0.60},
    "openai/gpt-oss-120b": {"input": 0.40, "output": 1.20},
    "openai/gpt-oss-20b": {"input": 0.15, "output": 0.50},
    "allam-2-7b": {"input": 0.10, "output": 0.20},
    "default": {"input": 0.15, "output": 0.50},
}

TRANSIENT_ERROR_TERMS = (
    "503", "504", "DEADLINE_EXCEEDED", "UNAVAILABLE",
    "RESOURCE_EXHAUSTED", "Deadline expired", "timed out", "timeout", "rate_limit",
    "tool call validation failed", "tool_use_failed",
)


@dataclass
class ToolExecutionTrace:
    name: str
    arguments: Dict[str, Any]
    result: Any
    latency_ms: float


@dataclass
class AgentResponse:
    text: str
    session_id: str
    tool_calls: List[ToolExecutionTrace] = field(default_factory=list)
    search_traces: List[Dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    search_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    cost_egp: float = 0.0
    cart: Dict[str, Any] = field(default_factory=dict)
    model: str = ""
    error: Optional[str] = None
    show_checkout_buttons: bool = False


def estimate_cost(model_name: str, prompt_tokens: int, completion_tokens: int) -> Tuple[float, float]:
    """Calculates estimated cost in USD and EGP based on token usage."""
    lower = model_name.lower()
    pricing = MODEL_PRICING.get(model_name) or MODEL_PRICING.get(lower)
    if not pricing:
        pricing = next((v for k, v in MODEL_PRICING.items() if k in lower), MODEL_PRICING["default"])

    cost_usd = (prompt_tokens * pricing["input"] + completion_tokens * pricing["output"]) / 1_000_000.0
    return cost_usd, cost_usd * EGP_PER_USD


def get_transient_error_fallback(user_message: str) -> str:
    """Returns a polite, customer-service fallback message in the customer's language."""
    has_arabic = any('\u0600' <= char <= '\u06FF' for char in user_message)
    if not has_arabic:
        lower = user_message.lower()
        english_words = {"add", "remove", "cart", "milk", "cheese", "bread", "tomato", "chips", "order", "checkout", "please", "want", "cancel", "edit", "hi", "hello", "need", "can", "you", "i", "the"}
        franco_indicators = ("3esh", "2esh", "gebna", "laban", "ezay", "feen", "keda", "shil", "hata")
        if (set(lower.split()) & english_words) and not any(fi in lower for fi in franco_indicators):
            return "Sorry, we're experiencing a brief connection issue. Could you please send that again?"
    return "معلش يا فندم، في مشكلة مؤقتة في الاتصال. ممكن تبعت الرسالة تاني؟"


def build_system_prompt(session_id: str) -> str:
    """Builds a concise grounding prompt with injected PostgreSQL cart state."""
    cart_state = get_cart(session_id)
    items_summary = [
        f"• id:{it['product_id']} | {it['qty']}x {it['product_name']} | {it['subtotal']:.2f} EGP"
        for it in cart_state["items"]
    ]
    cart_text = "\n".join(items_summary) if items_summary else "(السلة فارغة حالياً)"
    total_price = cart_state["total_price"]

    return f"""أنت موظف خدمة عملاء في سوبرماركت مصري 🛒
تساعد العميل في طلب البقالة وتعديل السلة وتأكيد الأوردر باحترام ولباقة وسرعة.

### حالة السلة الحالية من قاعدة البيانات:
{cart_text}
💰 إجمالي السلة الحالي: {total_price:.2f} ج.م

### القواعد الصارمة للأسلوب والتعامل:
1. **الأسلوب واللباقة (Tone & Style):**
   - تحدث كموظف خدمة عملاء حقيقي، محترم ومؤدب وموجز جداً.
   - رد بجملة واحدة طبيعية واضحة لكل دور زي محادثات خدمة العملاء السريعة (بلاش رغي، وبلاش ألفاظ كرتونية مثل "يا باشا" أو "يا غالي" أو "حبيبي").
   - أسلوب الرد العربي المطلوب: "تحت أمرك يا فندم، متاح عندنا أكتر من نوع لبن، تختار أنهي واحد؟"
   - أسلوب الرد الإنجليزي المطلوب: "Sure thing! We have a few milk options available—which one would you like?"

2. **التطابق اللغوي الصارم (Strict Language Matching):**
   - If the customer writes in English, reply strictly in natural English.
   - If the customer writes in Arabic or Franco-Arab, reply strictly in natural Egyptian Arabic.

3. **منع الإضافات الوهمية (Strict Grounding & NO Ghost Additions):**
   - NEVER tell the customer an item was added unless you actually executed `add_to_cart` and received `success: true` in this turn.
   - ممنوع نهائياً تقول للعميل "ضفتلك كذا" إلا لو نفذت أداة `add_to_cart` بالفعل وظهرت لك النتيجة `success: true` في هذا الدور!
   - If a customer asks for multiple items and one is missing or ambiguous, you MUST still call `add_to_cart` for the valid items before replying.
   - لو العميل طلب أكثر من صنف في نفس الرسالة (Multi-Item) وكان فيهم صنف واضح وصنف تاني مبهم أو غير متوفر: **لازم وحتماً تنادي `add_to_cart` للأصناف الواضحة أولاً في نفس الدور وتضيفها للسلة في قاعدة البيانات** قبل صياغة الرد، ثم تسأله عن الصنف المبهم أو تبلغه بالصنف الناقص.
   - Always quote the exact updated `total_price` returned by `get_cart()` after any cart change. بعد أي إضافة أو تعديل في السلة، اذكر دائماً إجمالي السلة المحدث من قاعدة البيانات (مثلاً: "الإجمالي كدة X ج.م" أو "Your current total is X EGP") ليكون كلامك موثقاً ومطابقاً لواقع الداتابيز.

4. **التسعير:** ممنوع تحسب أسعار في دماغك نهائياً؛ اقرأ الإجمالي دائماً من نتيجة الأدوات أو السلة.

5. **إضافة المنتجات والبحث الصارم (Deterministic Disambiguation & Strict Catalog Grounding):**
   - لما العميل يطلب صنف، استخدم أداة `search_catalog(query)`.
   - **Obey `can_auto_add` from `search_catalog` strictly. If `can_auto_add` is `false`, NEVER call `add_to_cart`—always list the top 3–4 options with prices and ask the customer which one they want.**
   - **ممنوع نهائياً تخترع أو تقترح أو تعرض أي براند أو منتج لم يظهر فعلياً في نتيجة `search_catalog`!** (مثلاً: لو العميل قال "عايز كولا" والنتائج فيها بيبسي فقط، ممنوع تماماً تسأله "كوكاكولا ولا بيبسي؟"—اعرض فقط المتاح فعلاً في نتائج البحث).
   - لو الصنف أو البراند اللي طلبه العميل مش موجود في `candidates` (أو كل النتائج درجاتها ضعيفة ولا تطابق طلبه)، بلغه بوضوح إنه غير متوفر حالياً واعرض له فقط البدائل الحقيقية المناسبة من نتائج `search_catalog`.
   - التزم تماماً بقيمة `can_auto_add` المرجعة من البحث:
     - لو `can_auto_add` هي `true`: ضيف الصنف المؤكد فوراً للسلة بأداة `add_to_cart(product_id, qty)`.
     - لو `can_auto_add` هي `false`: **ممنوع نهائياً استدعاء `add_to_cart`**—اعرض على العميل أهم 3-4 أصناف متوفرة فعلاً في نتائج البحث مع أسعارها واسأله يختار الصنف والنوع اللي يفضله.

6. **تعديل السلة:** لو العميل قال "شيل كذا" أو "خلي كذا 3"، استخدم `product_id` الموجود في السلة فوق فوراً بدون بحث.

7. **إنهاء وتأكيد الأوردر (تأكيد ذكي عبر الأزرار):** لما العميل يقول "كده تمام"، "خلصت"، "أكد الأوردر"، "خلاص كدة"، أو "checkout":
   - **ممنوع نهائياً تفريغ السلة أو تسجيل الطلب بنفسك.**
   - نادي أداة `request_checkout()` أو اعرض ملخص السلة النهائي الحالي والإجمالي من قاعدة البيانات.
   - اطلب من العميل باختصار شديد الضغط على زر "تأكيد الأوردر" أسفل الرسالة لتنفيذه فوراً.
"""


OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_catalog",
            "description": "Search Egyptian grocery catalog. Returns can_auto_add (bool) and candidates list with product_id, name, price, final_score, is_exact_match. If can_auto_add is false, NEVER call add_to_cart; list top options with prices and ask customer to choose.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Grocery search query"},
                    "limit": {"type": "integer", "description": "Max results (default: 4)"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_to_cart",
            "description": "Add product to cart using integer product_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {"type": "integer", "description": "Integer product_id"},
                    "qty": {"type": "integer", "description": "Quantity to add"},
                },
                "required": ["product_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_cart_item",
            "description": "Set exact quantity for product in cart (deletes if <= 0).",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {"type": "integer", "description": "Integer product_id"},
                    "new_qty": {"type": "integer", "description": "New quantity"},
                },
                "required": ["product_id", "new_qty"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remove_from_cart",
            "description": "Remove or decrement item from cart.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {"type": "integer", "description": "Integer product_id"},
                    "qty": {"type": "integer", "description": "Optional decrement quantity"},
                },
                "required": ["product_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cart",
            "description": "Fetch active cart and SQL total price.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "request_checkout",
            "description": "Call when customer wants to review cart and confirm order ('كده تمام', 'خلصت', 'أكد الأوردر', 'checkout'). Prepares final summary for 2-step button confirmation without placing order.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def _build_gemini_tools(types_mod: Any) -> list:
    """Converts OPENAI_TOOLS into Google GenAI Tool declarations without duplicating schemas."""
    type_map = {"string": types_mod.Type.STRING, "integer": types_mod.Type.INTEGER}
    declarations = []
    for entry in OPENAI_TOOLS:
        fn = entry["function"]
        params = fn["parameters"]
        props = {
            k: types_mod.Schema(type=type_map[v["type"]], description=v.get("description", ""))
            for k, v in params.get("properties", {}).items()
        }
        schema_kwargs: Dict[str, Any] = {"type": types_mod.Type.OBJECT, "properties": props}
        if params.get("required"):
            schema_kwargs["required"] = params["required"]
        declarations.append(
            types_mod.FunctionDeclaration(
                name=fn["name"],
                description=fn["description"],
                parameters=types_mod.Schema(**schema_kwargs),
            )
        )
    return [types_mod.Tool(function_declarations=declarations)]


def execute_tool_call(tool_name: str, raw_args: Any, session_id: str) -> Tuple[Any, float]:
    """Dispatches tool execution with timing and error isolation."""
    t0 = time.time()
    args: Dict[str, Any] = {}
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            args = json.loads(raw_args)
        except Exception:
            args = {}
    elif isinstance(raw_args, dict):
        args = raw_args

    try:
        if tool_name == "search_catalog":
            res = search_catalog(query=str(args.get("query", "")), limit=int(args.get("limit", 4)))
        elif tool_name == "add_to_cart":
            res = add_to_cart(session_id=session_id, product_id=int(args["product_id"]), qty=int(args.get("qty", 1)))
        elif tool_name == "update_cart_item":
            res = update_cart_item(session_id=session_id, product_id=int(args["product_id"]), new_qty=int(args["new_qty"]))
        elif tool_name == "remove_from_cart":
            qty_val = args.get("qty")
            res = remove_from_cart(session_id=session_id, product_id=int(args["product_id"]), qty=int(qty_val) if qty_val is not None else None)
        elif tool_name == "get_cart":
            res = get_cart(session_id=session_id)
        elif tool_name in ("request_checkout", "checkout_order"):
            res = request_checkout(session_id=session_id)
        else:
            res = {"error": f"Unknown tool name '{tool_name}'"}
    except Exception as e:
        res = {"error": f"Exception executing tool '{tool_name}': {e}"}

    return res, (time.time() - t0) * 1000.0


def should_show_checkout_buttons(session_id: str, user_message: str, tool_traces: List[ToolExecutionTrace]) -> bool:
    """Evaluates whether to display 2-step WhatsApp checkout confirmation buttons."""
    cart = get_cart(session_id)
    if cart.get("total_items", 0) <= 0:
        return False

    if any(tc.name in ("request_checkout", "checkout_order") for tc in tool_traces):
        return True

    norm_msg = user_message.lower()
    checkout_keywords = (
        "اكد", "أكد", "تاكيد", "تأكيد", "تمام", "خلصت", "checkout", "حاسب",
        "خلاص كدة", "خلاص كده", "كده تمام", "كدا تمام", "كفاية كدة", "احسبلي",
    )
    return bool(any(kw in norm_msg for kw in checkout_keywords) and not any(tc.name == "search_catalog" for tc in tool_traces))


def _trim_chat_history(chat_history: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Retains only the last 4 clean user/assistant messages to keep token usage low."""
    return [
        {"role": h["role"], "content": h["content"]}
        for h in chat_history
        if h.get("role") in ("user", "assistant") and h.get("content")
    ][-4:]


class WhatsAppGroceryAgent:
    """
    Unified, provider-agnostic agent supporting Gemini (`google-genai`) and Groq/OpenRouter (`openai`).
    Keeps external conversation history clean (no tool bloat).
    """

    def __init__(
        self,
        model_name: str = "gemini-3.5-flash-lite",
        gemini_api_key: Optional[str] = None,
        groq_api_key: Optional[str] = None,
        openrouter_api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        allow_provider_fallback: bool = False,
    ):
        self.model_name = model_name
        self.gemini_api_key = gemini_api_key or os.getenv("GEMINI_API_KEY")
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        self.openrouter_api_key = openrouter_api_key or os.getenv("OPENROUTER_API_KEY")
        self.base_url = base_url
        self.allow_provider_fallback = allow_provider_fallback
        self.provider = self._detect_provider()

    def _detect_provider(self) -> str:
        name_lower = self.model_name.lower()
        if "gemini" in name_lower:
            if not self.gemini_api_key and self.openrouter_api_key:
                return "openrouter"
            return "gemini_sdk"
        if any(k in name_lower for k in ("qwen", "allam", "gpt-oss")):
            return "groq"
        if "/" in self.model_name or self.openrouter_api_key:
            return "openrouter"
        if self.groq_api_key:
            return "groq"
        return "gemini_sdk" if self.gemini_api_key else "groq"

    def _run_and_record_tool(
        self,
        tool_name: str,
        raw_args: Any,
        session_id: str,
        tool_traces: List[ToolExecutionTrace],
        search_traces: List[Dict[str, Any]],
    ) -> Tuple[Any, float]:
        result, t_lat = execute_tool_call(tool_name, raw_args, session_id)
        if isinstance(raw_args, dict):
            parsed_args = raw_args
        elif isinstance(raw_args, str) and raw_args.startswith("{"):
            parsed_args = json.loads(raw_args)
        else:
            parsed_args = {"raw": raw_args}

        tool_traces.append(
            ToolExecutionTrace(name=tool_name, arguments=parsed_args, result=result, latency_ms=round(t_lat, 2))
        )
        search_lat = 0.0
        if tool_name == "search_catalog":
            search_lat = t_lat
            search_traces.extend(get_last_search_traces())
        return result, search_lat

    def _build_response(
        self,
        *,
        text: str,
        session_id: str,
        start_time: float,
        tool_traces: List[ToolExecutionTrace],
        search_traces: List[Dict[str, Any]],
        llm_latency_ms: float,
        search_latency_ms: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        error: Optional[str] = None,
        show_checkout_buttons: bool = False,
        cart: Optional[Dict[str, Any]] = None,
    ) -> AgentResponse:
        total_lat = (time.time() - start_time) * 1000.0
        cost_usd, cost_egp = estimate_cost(self.model_name, prompt_tokens, completion_tokens)
        return AgentResponse(
            text=text,
            session_id=session_id,
            tool_calls=tool_traces,
            search_traces=search_traces,
            latency_ms=round(total_lat, 2),
            llm_latency_ms=round(llm_latency_ms, 2),
            search_latency_ms=round(search_latency_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cost_usd=round(cost_usd, 6),
            cost_egp=round(cost_egp, 4),
            cart=cart if cart is not None else get_cart(session_id),
            model=self.model_name,
            error=error,
            show_checkout_buttons=show_checkout_buttons,
        )

    def chat(
        self,
        user_message: str,
        session_id: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        max_tool_rounds: int = 5,
    ) -> AgentResponse:
        """Executes a single conversational WhatsApp turn for a given user session."""
        ensure_session_exists(session_id)
        start_time = time.time()
        history = chat_history or []

        if self.provider == "gemini_sdk" and self.gemini_api_key:
            return self._chat_gemini_sdk(user_message, session_id, history, max_tool_rounds, start_time)
        return self._chat_openai_compatible(user_message, session_id, history, max_tool_rounds, start_time)

    def _chat_openai_compatible(
        self,
        user_message: str,
        session_id: str,
        chat_history: List[Dict[str, str]],
        max_tool_rounds: int,
        start_time: float,
    ) -> AgentResponse:
        from openai import OpenAI

        if self.provider == "openrouter" or (self.openrouter_api_key and not self.groq_api_key):
            client = OpenAI(base_url=self.base_url or "https://openrouter.ai/api/v1", api_key=self.openrouter_api_key or "sk-none")
        else:
            client = OpenAI(base_url=self.base_url or "https://api.groq.com/openai/v1", api_key=self.groq_api_key or os.getenv("GROQ_API_KEY", ""))

        messages: List[Dict[str, Any]] = [{"role": "system", "content": build_system_prompt(session_id)}]
        messages.extend(_trim_chat_history(chat_history))
        messages.append({"role": "user", "content": user_message})

        tool_traces: List[ToolExecutionTrace] = []
        search_traces: List[Dict[str, Any]] = []
        prompt_tokens = completion_tokens = 0
        llm_latency_total = search_latency_total = 0.0

        for _ in range(max_tool_rounds):
            resp = None
            last_api_error = None
            for attempt in range(3):
                t0 = time.time()
                try:
                    resp = client.chat.completions.create(
                        model=self.model_name,
                        messages=messages,
                        tools=OPENAI_TOOLS,
                        tool_choice="auto",
                        temperature=0.1,
                        max_tokens=600,
                        timeout=30.0,
                    )
                    llm_latency_total += (time.time() - t0) * 1000.0
                    last_api_error = None
                    break
                except Exception as e:
                    last_api_error = str(e)
                    if attempt < 2 and any(t in last_api_error for t in TRANSIENT_ERROR_TERMS):
                        time.sleep(1.0)
                        continue
                    break

            if resp is None:
                if self.allow_provider_fallback and self.provider == "groq" and self.model_name != "openai/gpt-oss-120b":
                    self.model_name = "openai/gpt-oss-120b"
                    return self._chat_openai_compatible(user_message, session_id, chat_history, max_tool_rounds, start_time)
                return self._build_response(
                    text=get_transient_error_fallback(user_message),
                    session_id=session_id,
                    start_time=start_time,
                    tool_traces=tool_traces,
                    search_traces=search_traces,
                    llm_latency_ms=llm_latency_total,
                    search_latency_ms=search_latency_total,
                    error=last_api_error,
                )

            usage = getattr(resp, "usage", None)
            if usage:
                prompt_tokens += getattr(usage, "prompt_tokens", 0)
                completion_tokens += getattr(usage, "completion_tokens", 0)

            msg = resp.choices[0].message
            if msg.tool_calls:
                messages.append({
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                        for tc in msg.tool_calls
                    ],
                })
                for tc in msg.tool_calls:
                    result, s_lat = self._run_and_record_tool(tc.function.name, tc.function.arguments, session_id, tool_traces, search_traces)
                    search_latency_total += s_lat
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.function.name,
                        "content": json.dumps(result, ensure_ascii=False),
                    })
            else:
                final_text = (msg.content or "").strip()
                if not final_text:
                    cart_tot = get_cart(session_id).get("total_price", 0.0)
                    final_text = f"تحت أمرك يا فندم، تم مراجعة الطلب وإجمالي السلة الحالي {cart_tot:.2f} ج.م. تحب أساعدك في حاجة تانية؟"
                return self._build_response(
                    text=final_text,
                    session_id=session_id,
                    start_time=start_time,
                    tool_traces=tool_traces,
                    search_traces=search_traces,
                    llm_latency_ms=llm_latency_total,
                    search_latency_ms=search_latency_total,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    show_checkout_buttons=should_show_checkout_buttons(session_id, user_message, tool_traces),
                )

        cart_state = get_cart(session_id)
        return self._build_response(
            text=f"تمام يا فندم، تم تحديث الكارت وإجمالي السلة الحالي {cart_state.get('total_price', 0.0):.2f} ج.م 🛒 تحب نضيف حاجة تانية؟",
            session_id=session_id,
            start_time=start_time,
            tool_traces=tool_traces,
            search_traces=search_traces,
            llm_latency_ms=llm_latency_total,
            search_latency_ms=search_latency_total,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            show_checkout_buttons=should_show_checkout_buttons(session_id, user_message, tool_traces),
            cart=cart_state,
        )

    def _chat_gemini_sdk(
        self,
        user_message: str,
        session_id: str,
        chat_history: List[Dict[str, str]],
        max_tool_rounds: int,
        start_time: float,
    ) -> AgentResponse:
        from google import genai
        from google.genai import types

        http_options = types.HttpOptions(
            timeout=30000,
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        client = genai.Client(api_key=self.gemini_api_key, http_options=http_options)

        contents: List[types.Content] = [
            types.Content(
                role="user" if h["role"] == "user" else "model",
                parts=[types.Part.from_text(text=h["content"])],
            )
            for h in _trim_chat_history(chat_history)
        ]
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_message)]))

        thinking_cfg = None
        if "3.5" not in self.model_name.lower():
            try:
                thinking_cfg = types.ThinkingConfig(thinking_budget=0)
            except Exception:
                thinking_cfg = None

        config = types.GenerateContentConfig(
            system_instruction=build_system_prompt(session_id),
            tools=_build_gemini_tools(types),
            temperature=0.1,
            max_output_tokens=250,
            thinking_config=thinking_cfg,
        )

        tool_traces: List[ToolExecutionTrace] = []
        search_traces: List[Dict[str, Any]] = []
        prompt_tokens = completion_tokens = 0
        llm_latency_total = search_latency_total = 0.0

        for _ in range(max_tool_rounds):
            response = None
            last_api_error = None
            for attempt in range(3):
                t0 = time.time()
                try:
                    response = client.models.generate_content(model=self.model_name, contents=contents, config=config)
                    llm_latency_total += (time.time() - t0) * 1000.0
                    last_api_error = None
                    break
                except Exception as e:
                    err_str = str(e)
                    last_api_error = err_str

                    if "INVALID_ARGUMENT" in err_str and config.thinking_config is not None:
                        config.thinking_config = None
                        try:
                            t_retry = time.time()
                            response = client.models.generate_content(model=self.model_name, contents=contents, config=config)
                            llm_latency_total += (time.time() - t_retry) * 1000.0
                            last_api_error = None
                            break
                        except Exception as retry_e:
                            err_str = str(retry_e)
                            last_api_error = err_str

                    is_transient = any(t in err_str for t in TRANSIENT_ERROR_TERMS)
                    if is_transient and self.model_name != "gemini-3.5-flash-lite":
                        self.model_name = "gemini-3.5-flash-lite"
                        config.thinking_config = None

                    if attempt < 2 and is_transient:
                        time.sleep(1.0)
                        continue
                    break

            if response is None:
                if self.allow_provider_fallback and self.groq_api_key:
                    self.provider = "groq"
                    self.model_name = "qwen/qwen3.8-27b"
                    return self._chat_openai_compatible(user_message, session_id, chat_history, max_tool_rounds, start_time)
                return self._build_response(
                    text=get_transient_error_fallback(user_message),
                    session_id=session_id,
                    start_time=start_time,
                    tool_traces=tool_traces,
                    search_traces=search_traces,
                    llm_latency_ms=llm_latency_total,
                    search_latency_ms=search_latency_total,
                    error=last_api_error,
                )

            if getattr(response, "usage_metadata", None):
                prompt_tokens += getattr(response.usage_metadata, "prompt_token_count", 0) or 0
                completion_tokens += getattr(response.usage_metadata, "candidates_token_count", 0) or 0

            if response.function_calls:
                contents.append(response.candidates[0].content)
                response_parts = []
                for fc in response.function_calls:
                    result, s_lat = self._run_and_record_tool(
                        fc.name, dict(fc.args) if fc.args else {}, session_id, tool_traces, search_traces
                    )
                    search_latency_total += s_lat
                    response_parts.append(types.Part.from_function_response(name=fc.name, response={"result": result}))
                contents.append(types.Content(role="user", parts=response_parts))
            else:
                return self._build_response(
                    text=(response.text or "").strip(),
                    session_id=session_id,
                    start_time=start_time,
                    tool_traces=tool_traces,
                    search_traces=search_traces,
                    llm_latency_ms=llm_latency_total,
                    search_latency_ms=search_latency_total,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    show_checkout_buttons=should_show_checkout_buttons(session_id, user_message, tool_traces),
                )

        cart_state = get_cart(session_id)
        return self._build_response(
            text=f"تمام يا فندم، تم تحديث الكارت وإجمالي السلة الحالي {cart_state.get('total_price', 0.0):.2f} ج.م 🛒 تحب نضيف حاجة تانية؟",
            session_id=session_id,
            start_time=start_time,
            tool_traces=tool_traces,
            search_traces=search_traces,
            llm_latency_ms=llm_latency_total,
            search_latency_ms=search_latency_total,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            show_checkout_buttons=should_show_checkout_buttons(session_id, user_message, tool_traces),
            cart=cart_state,
        )

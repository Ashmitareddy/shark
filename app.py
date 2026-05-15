"""AI Sharks — parallel Shark Tank pitch simulator powered by Groq."""

from __future__ import annotations

import os
import random
import re
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from groq import Groq

# ---------------------------------------------------------------------------
# Environment & client
# ---------------------------------------------------------------------------
_APP_DIR = Path(__file__).resolve().parent
_ENV_PATH = _APP_DIR / ".env"
if _ENV_PATH.exists():
    load_dotenv(_ENV_PATH)

MODEL = "llama3-8b-8192"
SHARK_KEYS = ("tech", "finance", "marketing")
SHARK_META = {
    "tech": {"label": "Tech Shark", "emoji": "💻", "accent": "#3b82f6"},
    "finance": {"label": "Finance Shark", "emoji": "💰", "accent": "#22c55e"},
    "marketing": {"label": "Marketing Shark", "emoji": "🚀", "accent": "#f97316"},
}

FIRST_NAMES = [
    "Tara", "Marcus", "Priya", "Jordan", "Elena", "Kai", "Sofia", "Derek",
    "Amara", "Leo", "Nina", "Omar",
]
TECH_TITLES = [
    ("CTO", "FutureScale"), ("VP Engineering", "Nebula Labs"),
    ("Chief Architect", "QuantumStack"), ("Head of AI", "SynthForge"),
]
FINANCE_TITLES = [
    ("Managing Partner", "Apex Capital"), ("CFO", "Meridian Growth"),
    ("Principal", "Summit Ventures"), ("Director", "Ironclad Equity"),
]
MARKETING_TITLES = [
    ("CMO", "Velocity Brands"), ("Growth Lead", "Pulse Media"),
    ("Brand Director", "Orbit Collective"), ("VP Marketing", "Sparkline"),
]
CREDENTIALS = {
    "tech": [
        "Ex-FAANG, 3 exits in infra & AI.",
        "Scaled platforms to 50M+ users.",
        "Deep ML + cloud architecture investor.",
    ],
    "finance": [
        "$400M deployed across SaaS & fintech.",
        "Former Goldman, loves unit economics.",
        "Specializes in ARR multiples & runway.",
    ],
    "marketing": [
        "Built 12 brands from zero to category leaders.",
        "DTC & PLG growth obsessive.",
        "Performance marketing + community playbooks.",
    ],
}

CONCISE_RULE = (
    "Reply in MAX 1-2 short sentences. No greetings, bullets, or filler. "
    "End with exactly one tag: [INTEREST:+N] or [INTEREST:-N] where N is 1-15 "
    "(positive if more excited, negative if less)."
)
VERDICT_RULE = (
    "Reply in MAX 2 short sentences. First sentence: say DEAL or I'M OUT in caps. "
    "Second: one sentence of terms (if DEAL) or reason (if OUT). No other text."
)


def _get_api_key() -> str | None:
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("GROQ_API_KEY")
    except Exception:
        return None


def _groq_client() -> Groq | None:
    key = _get_api_key()
    if not key:
        return None
    return Groq(api_key=key)


def _chat(client: Groq, system: str, user: str, max_tokens: int = 120) -> str:
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        max_tokens=max_tokens,
        temperature=0.7,
    )
    return (resp.choices[0].message.content or "").strip()


def _word_count(text: str) -> int:
    return len(text.split())


def _parse_interest_delta(text: str) -> int:
    m = re.search(r"\[INTEREST:([+-]?\d+)\]", text, re.I)
    if m:
        return max(-15, min(15, int(m.group(1))))
    return 0


def _strip_interest_tag(text: str) -> str:
    return re.sub(r"\s*\[INTEREST:[+-]?\d+\]\s*", "", text, flags=re.I).strip()


def _random_profile(shark_key: str) -> dict:
    name = random.choice(FIRST_NAMES)
    if shark_key == "tech":
        title, co = random.choice(TECH_TITLES)
        epithet = "Tech Titan"
    elif shark_key == "finance":
        title, co = random.choice(FINANCE_TITLES)
        epithet = "Finance Fox"
    else:
        title, co = random.choice(MARKETING_TITLES)
        epithet = "Growth Guru"
    cred = random.choice(CREDENTIALS[shark_key])
    return {
        "display_name": f"{epithet} {name}",
        "title": f"{title} of {co}",
        "credentials": cred,
    }


def _init_state() -> None:
    if st.session_state.get("_core_ready"):
        return
    st.session_state._core_ready = True
    st.session_state.idea_text = ""
    st.session_state.idea_validated = False
    st.session_state.clarify_questions: list[str] = []
    st.session_state.panel_unlocked = False
    st.session_state.profiles = {
        k: _random_profile(k) for k in SHARK_KEYS
    }
    for k in SHARK_KEYS:
        st.session_state[f"{k}_history"] = []
        st.session_state[f"{k}_interest"] = 50
        st.session_state[f"{k}_turns"] = 0
        st.session_state[f"{k}_locked"] = False
        st.session_state[f"{k}_verdict"] = None


def _shark_system(shark_key: str, profile: dict, idea: str) -> str:
    personas = {
        "tech": "You are a technical investor shark. Probe feasibility, moat, and build risk.",
        "finance": "You are a finance investor shark. Probe margins, TAM, CAC/LTV, and valuation.",
        "marketing": "You are a marketing investor shark. Probe GTM, brand, distribution, and retention.",
    }
    return (
        f"{personas[shark_key]} You are {profile['display_name']}, {profile['title']}. "
        f"{profile['credentials']} The startup pitch: {idea}. {CONCISE_RULE}"
    )


def _validate_idea(client: Groq, idea: str) -> tuple[bool, list[str]]:
    if _word_count(idea) < 15:
        q = _chat(
            client,
            "You help founders sharpen pitches. " + CONCISE_RULE.replace("[INTEREST:+N]", ""),
            f"This pitch is too short ({_word_count(idea)} words). "
            f"Ask exactly 2 sharp clarifying questions about the idea (no answers): {idea}",
            max_tokens=100,
        )
        questions = [s.strip() for s in re.split(r"(?<=[?])\s+", q) if "?" in s][:2]
        if not questions:
            questions = [q] if q else [
                "What problem are you solving and for whom?",
                "How do you make money in year one?",
            ]
        return False, questions[:2]

    check = _chat(
        client,
        "Judge if a startup pitch is specific enough for investors. "
        "Reply ONLY: VALID or VAGUE. If VAGUE add one line with 1-2 questions.",
        f"Pitch:\n{idea}",
        max_tokens=80,
    )
    if check.upper().startswith("VALID"):
        return True, []
    lines = [ln.strip() for ln in check.split("\n") if "?" in ln]
    if not lines:
        lines = [
            "What is your unfair advantage?",
            "Who pays you first and why now?",
        ]
    return False, lines[:2]


def _final_verdict(client: Groq, shark_key: str, profile: dict, idea: str, history: list, interest: int) -> str:
    transcript = "\n".join(
        f"{m['role']}: {m['content']}" for m in history[-8:]
    )
    system = (
        f"You are {profile['display_name']}, {profile['title']}. "
        f"Current interest level: {interest}%. Pitch: {idea}. {VERDICT_RULE}"
    )
    user = f"Conversation:\n{transcript}\n\nGive your final shark tank decision."
    return _chat(client, system, user, max_tokens=100)


def _inject_css() -> None:
    st.markdown(
        """
        <style>
        .stApp { background: linear-gradient(160deg, #0f1419 0%, #1a1f2e 50%, #0d1117 100%); }
        h1, h2, h3, p, label, .stMarkdown { color: #e6edf3 !important; }
        div[data-testid="stVerticalBlock"] > div:has(> div.shark-card) {
            border-radius: 12px;
        }
        .shark-card {
            border: 1px solid #30363d;
            border-radius: 12px;
            padding: 1rem 1.1rem 0.5rem;
            background: #161b22;
            box-shadow: 0 8px 24px rgba(0,0,0,0.35);
            margin-bottom: 0.5rem;
        }
        .shark-name { font-size: 1.05rem; font-weight: 700; margin: 0; }
        .shark-title { font-size: 0.85rem; color: #8b949e !important; margin: 0.15rem 0 0.5rem; }
        .shark-cred { font-size: 0.8rem; color: #c9d1d9 !important; font-style: italic; }
        .verdict-deal {
            border: 2px solid #3fb950;
            background: #0d2818;
            padding: 0.75rem;
            border-radius: 8px;
            margin-top: 0.5rem;
        }
        .verdict-out {
            border: 2px solid #f85149;
            background: #2d1214;
            padding: 0.75rem;
            border-radius: 8px;
            margin-top: 0.5rem;
        }
        .idea-box {
            border: 1px solid #388bfd;
            background: #0d1117;
            padding: 1rem;
            border-radius: 10px;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_card_header(shark_key: str, profile: dict) -> None:
    meta = SHARK_META[shark_key]
    st.markdown(
        f"""
        <div class="shark-card">
        <p class="shark-name">{meta['emoji']} {profile['display_name']}</p>
        <p class="shark-title">{meta['label']} · {profile['title']}</p>
        <p class="shark-cred">{profile['credentials']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_history(history: list[dict]) -> None:
    for msg in history:
        if msg["role"] == "user":
            st.chat_message("user").write(msg["content"])
        else:
            st.chat_message("assistant").write(msg["content"])


def _idea_phase(client: Groq) -> None:
    st.markdown('<div class="idea-box">', unsafe_allow_html=True)
    st.subheader("🦈 Pitch Your Startup")
    st.caption("Describe your idea clearly. The shark panel unlocks after validation.")

    with st.form("idea_form", clear_on_submit=False):
        idea_input = st.text_area(
            "Your pitch",
            value=st.session_state.idea_text,
            height=140,
            placeholder="e.g. AI-powered inventory optimizer for indie retailers…",
            key="idea_input_area",
        )
        submitted = st.form_submit_button("Submit pitch", type="primary", use_container_width=True)

    if submitted and idea_input.strip():
        st.session_state.idea_text = idea_input.strip()
        with st.spinner("Validating pitch…"):
            ok, questions = _validate_idea(client, st.session_state.idea_text)
        if ok:
            st.session_state.idea_validated = True
            st.session_state.panel_unlocked = True
            st.session_state.clarify_questions = []
            st.success("Pitch accepted — the sharks are listening!")
            st.rerun()
        else:
            st.session_state.idea_validated = False
            st.session_state.panel_unlocked = False
            st.session_state.clarify_questions = questions
            st.warning("We need a sharper pitch before the panel opens.")
            st.rerun()

    if st.session_state.clarify_questions and not st.session_state.idea_validated:
        st.markdown("**Clarifying questions:**")
        for q in st.session_state.clarify_questions:
            st.markdown(f"- {q}")
        with st.form("clarify_form"):
            refined = st.text_area(
                "Refine your pitch (answer the questions above)",
                height=120,
                key="clarify_refine_area",
            )
            if st.form_submit_button("Resubmit refined pitch", use_container_width=True):
                if refined.strip():
                    combined = f"{st.session_state.idea_text}\n\nRefinement: {refined.strip()}"
                    st.session_state.idea_text = combined
                    with st.spinner("Re-validating…"):
                        ok, questions = _validate_idea(client, st.session_state.idea_text)
                    if ok:
                        st.session_state.idea_validated = True
                        st.session_state.panel_unlocked = True
                        st.session_state.clarify_questions = []
                        st.success("Pitch accepted!")
                        st.rerun()
                    else:
                        st.session_state.clarify_questions = questions
                        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


def _handle_shark_turn(client: Groq, shark_key: str, user_msg: str) -> None:
    profile = st.session_state.profiles[shark_key]
    history_key = f"{shark_key}_history"
    interest_key = f"{shark_key}_interest"
    turns_key = f"{shark_key}_turns"
    locked_key = f"{shark_key}_locked"

    if st.session_state[locked_key]:
        return

    st.session_state[history_key].append({"role": "user", "content": user_msg})
    st.session_state[turns_key] += 1

    if st.session_state[turns_key] >= 3:
        verdict = _final_verdict(
            client,
            shark_key,
            profile,
            st.session_state.idea_text,
            st.session_state[history_key],
            st.session_state[interest_key],
        )
        st.session_state[f"{shark_key}_verdict"] = verdict
        st.session_state[locked_key] = True
        st.session_state[history_key].append({"role": "assistant", "content": verdict})
        return

    reply = _chat(
        client,
        _shark_system(shark_key, profile, st.session_state.idea_text),
        user_msg,
    )
    delta = _parse_interest_delta(reply)
    clean = _strip_interest_tag(reply)
    new_interest = max(0, min(100, st.session_state[interest_key] + delta))
    st.session_state[interest_key] = new_interest
    st.session_state[history_key].append({"role": "assistant", "content": clean})


def _shark_column(client: Groq, shark_key: str, col) -> None:
    profile = st.session_state.profiles[shark_key]
    meta = SHARK_META[shark_key]
    interest = st.session_state[f"{shark_key}_interest"]
    locked = st.session_state[f"{shark_key}_locked"]
    verdict = st.session_state[f"{shark_key}_verdict"]
    turns = st.session_state[f"{shark_key}_turns"]

    with col:
        with st.container():
            _render_card_header(shark_key, profile)
            st.caption(f"Investment Interest · Turn {min(turns, 3)}/3")
            st.progress(interest / 100.0)
            st.markdown(
                f"<span style='color:{meta['accent']};font-weight:600;'>{interest}%</span>",
                unsafe_allow_html=True,
            )

            if st.session_state[f"{shark_key}_history"]:
                _render_history(st.session_state[f"{shark_key}_history"])

            if locked and verdict:
                upper = verdict.upper()
                if "DEAL" in upper and "I'M OUT" not in upper:
                    css = "verdict-deal"
                    label = "✅ DEAL"
                else:
                    css = "verdict-out"
                    label = "❌ I'M OUT"
                st.markdown(
                    f'<div class="{css}"><strong>{label}</strong><br>{verdict}</div>',
                    unsafe_allow_html=True,
                )
            elif not st.session_state.panel_unlocked:
                st.info("Panel locked until your pitch is validated.")
            elif not locked:
                with st.form(f"chat_form_{shark_key}", clear_on_submit=True):
                    prompt = st.text_input(
                        f"Reply to {profile['display_name'].split()[-1]}",
                        key=f"input_{shark_key}",
                        placeholder="Answer this shark…",
                    )
                    send = st.form_submit_button("Send", use_container_width=True)
                if send and prompt.strip():
                    _handle_shark_turn(client, shark_key, prompt.strip())
                    st.rerun()
            else:
                st.caption("This shark has made a final decision.")


def main() -> None:
    st.set_page_config(
        page_title="AI Sharks",
        page_icon="🦈",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_css()
    _init_state()

    st.title("🦈 AI Sharks")
    st.markdown(
        "<p style='color:#8b949e;margin-top:-0.5rem;'>Shark Tank simulator — "
        "three AI investors. One pitch. Parallel negotiations.</p>",
        unsafe_allow_html=True,
    )

    client = _groq_client()
    if client is None:
        st.error(
            "GROQ_API_KEY not found. Add it to `.env` locally or "
            "Streamlit Cloud **Secrets** (Advanced settings)."
        )
        st.stop()

    if not st.session_state.panel_unlocked:
        _idea_phase(client)
        return

    st.success(f"**Active pitch:** {st.session_state.idea_text[:200]}{'…' if len(st.session_state.idea_text) > 200 else ''}")
    if st.button("Edit pitch (resets panel)", type="secondary"):
        st.session_state.panel_unlocked = False
        st.session_state.idea_validated = False
        for k in SHARK_KEYS:
            st.session_state[f"{k}_history"] = []
            st.session_state[f"{k}_interest"] = 50
            st.session_state[f"{k}_turns"] = 0
            st.session_state[f"{k}_locked"] = False
            st.session_state[f"{k}_verdict"] = None
        st.rerun()

    cols = st.columns(3)
    for i, shark_key in enumerate(SHARK_KEYS):
        _shark_column(client, shark_key, cols[i])


if __name__ == "__main__":
    main()

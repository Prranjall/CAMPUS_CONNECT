
import json
import html
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

APP_DIR = Path(__file__).parent
COLLEGE_FILE = APP_DIR / "data" / "colleges.json"

st.set_page_config(
    page_title="CampusConnect | Multi-College Enquiry",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. LOAD COLLEGE DATABASE
# ============================================================

@st.cache_data
def load_colleges():
    if not COLLEGE_FILE.exists():
        st.error(f"College database not found: {COLLEGE_FILE}")
        st.stop()

    with open(COLLEGE_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


COLLEGES = load_colleges()

CATEGORY_INFO = {
    "Admissions": "admission_info",
    "Courses": "courses",
    "Fees": "fees_info",
    "Scholarships": "scholarship_info",
    "Hostel": "hostel_info",
    "Placements": "placement_info",
    "Facilities": "facilities_info",
    "About College": "about_info",
    "Contact": "contact_info",
}

CATEGORY_ICONS = {
    "Admissions": "🎓",
    "Courses": "📚",
    "Fees": "💳",
    "Scholarships": "🏆",
    "Hostel": "🏠",
    "Placements": "💼",
    "Facilities": "🏫",
    "About College": "ℹ️",
    "Contact": "📞",
}


# ============================================================
# 3. SESSION STATE
# ============================================================

if "active_college_key" not in st.session_state:
    st.session_state.active_college_key = (
        "GGITS" if "GGITS" in COLLEGES else list(COLLEGES)[0]
    )

if "page_nav" not in st.session_state:
    st.session_state.page_nav = "College Home"

if "selected_category" not in st.session_state:
    st.session_state.selected_category = "Admissions"


# ============================================================
# 4. COLLEGE SELECTION CALLBACKS
# ============================================================

def explore_college(key):
    """Select a college and open its enquiry centre."""
    st.session_state.active_college_key = key
    st.session_state.sidebar_college_widget = key
    st.session_state.page_nav = "Enquiry Centre"
    st.session_state.selected_category = "Admissions"


def sync_college():
    st.session_state.active_college_key = (
        st.session_state.sidebar_college_widget
    )


def select_category(category):
    st.session_state.selected_category = category


current_key = st.session_state.active_college_key
current = COLLEGES[current_key]


# ============================================================
# 5. INFORMATION FUNCTIONS
# ============================================================

def college_contact_text(college):
    phones = college.get("phone", [])

    if isinstance(phones, str):
        phones = [phones]

    return (
        f"Address: {college.get('address', 'Not listed')}\n"
        f"Phone: {', '.join(phones) or 'Not listed'}\n"
        f"Email: {college.get('email', 'Not listed')}\n"
        f"Website: {college.get('website', 'Not listed')}"
    )


def category_answer(college, category):
    if category == "Contact":
        return college_contact_text(college)

    field = CATEGORY_INFO[category]

    value = college.get(
        field,
        "Please contact the institute for verified information."
    )

    if isinstance(value, list):
        return "\n".join("• " + str(item) for item in value)

    return str(value)


def safe(value):
    return html.escape(str(value))


# ============================================================
# 6. NLP ENGINE: TF-IDF + COSINE SIMILARITY
# ============================================================

def make_faqs(college):

    questions = {
        "Admissions": [
            "How can I get admission?",
            "What is the admission process?",
            "What is the eligibility for admission?",
            "How to apply for admission?",
            "What documents are required for admission?",
        ],

        "Courses": [
            "Which courses are available?",
            "What branches are offered?",
            "Does this college offer CSE?",
            "Does this college offer AI ML?",
            "Tell me about engineering courses.",
        ],

        "Fees": [
            "What is the fee structure?",
            "How much are the college fees?",
            "What is the tuition fee?",
            "How can I pay fees?",
        ],

        "Scholarships": [
            "Are scholarships available?",
            "How can I apply for a scholarship?",
            "What scholarship schemes are available?",
        ],

        "Hostel": [
            "Is hostel available?",
            "What are hostel facilities?",
            "What are hostel charges?",
        ],

        "Placements": [
            "What are the placement details?",
            "Which companies visit the college?",
            "What is the placement process?",
            "How can I contact placement cell?",
        ],

        "Facilities": [
            "What facilities are available?",
            "Is transport available?",
            "Tell me about campus facilities.",
            "Is library available?",
        ],

        "About College": [
            "Tell me about this college.",
            "Is this college affiliated to RGPV?",
            "Give me college information.",
            "Where is the college located?",
        ],

        "Contact": [
            "What is the college address?",
            "Give me contact number and email.",
            "How can I contact the college?",
            "What is the official website?",
        ],
    }

    faqs = []

    for category, category_questions in questions.items():

        answer = category_answer(college, category)

        for question in category_questions:
            faqs.append({
                "question": question,
                "answer": answer,
                "category": category,
            })

    return faqs


def build_index(faqs):

    corpus = [
        faq["question"] + " " + faq["category"]
        for faq in faqs
    ]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
    )

    matrix = vectorizer.fit_transform(corpus)

    return vectorizer, matrix


def answer_query(query, faqs, vectorizer, matrix):

    if not query.strip():
        return "Please enter a question.", 0.0, None

    query_vector = vectorizer.transform([query])

    scores = cosine_similarity(
        query_vector,
        matrix
    ).flatten()

    index = int(scores.argmax())
    score = float(scores[index])

    if score < 0.08:
        return (
            "Sorry, I could not find a sufficiently matching answer "
            "in this college's knowledge base. Please try another "
            "question or contact the institute directly."
        ), score, None

    return faqs[index]["answer"], score, faqs[index]


# ============================================================
# 7. PROFESSIONAL DASHBOARD DESIGN
# ============================================================

st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@600;700;800&display=swap'
);

:root {
    --navy: #081a43;
    --blue: #225be7;
    --ink: #17294b;
    --muted: #596985;
    --line: #dfe7f3;
}

html, body, [class*="css"], .stApp {
    font-family: 'DM Sans', sans-serif !important;
    color: var(--ink) !important;
}

.stApp {
    background: #f3f6fc !important;
}

[data-testid="stAppViewContainer"] {
    background: #f3f6fc !important;
}

[data-testid="stMain"] {
    color: #17294b !important;
}

.block-container {
    max-width: 1450px !important;
    padding-top: 1.5rem !important;
    padding-bottom: 2rem !important;
}

[data-testid="stMain"] p,
[data-testid="stMain"] li,
[data-testid="stMain"] label,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] {
    color: #17294b !important;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #071633,
        #102958
    ) !important;
}

[data-testid="stSidebar"] * {
    color: #f0f5ff !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 10px 12px;
    border-radius: 10px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #203b70;
}

[data-testid="stSidebar"] [data-testid="stSelectbox"] div {
    color: #17294b !important;
}

.brand {
    text-align: center;
    padding: 12px 2px 28px;
}

.brand-icon {
    margin: auto auto 12px;
    width: 60px;
    height: 60px;
    border-radius: 18px;
    background: linear-gradient(135deg, #6590ff, #2058df);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 29px;
}

.brand-title {
    font-family: Manrope, sans-serif;
    font-size: 23px;
    font-weight: 800;
    color: white !important;
}

.brand-sub {
    font-size: 10px;
    letter-spacing: 2px;
    color: #a5c4ff !important;
    font-weight: 800;
}

.side-label {
    font-size: 10px;
    letter-spacing: 1.8px;
    color: #91a8d5 !important;
    font-weight: 800;
    margin: 15px 0;
}

/* HERO */

.hero {
    background: linear-gradient(
        110deg,
        #071b58,
        #1544b5 60%,
        #2769f1
    );
    border-radius: 20px;
    padding: 30px 32px;
    color: white;
    box-shadow: 0 13px 30px #173d8b20;
    margin-bottom: 20px;
}

.hero small {
    color: #d7e4ff !important;
    font-weight: 800;
    letter-spacing: 1.5px;
}

.hero h1 {
    color: white !important;
    font: 800 30px Manrope, sans-serif;
    margin: 10px 0;
}

.hero p {
    color: #eef3ff !important;
    font-size: 14px;
}

.hero .tag {
    display: inline-block;
    color: white !important;
    background: #ffffff25;
    border: 1px solid #ffffff55;
    border-radius: 30px;
    padding: 8px 14px;
    margin-top: 12px;
    font-size: 11px;
}

/* METRIC CARDS */

.card {
    background: white;
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 19px;
    box-shadow: 0 5px 17px #17345f08;
    margin-bottom: 12px;
}

.card-title {
    font: 800 17px Manrope, sans-serif;
    color: #14264a !important;
}

.metric {
    display: flex;
    align-items: center;
    gap: 13px;
    min-height: 83px;
}

.metric-icon {
    width: 47px;
    height: 47px;
    border-radius: 14px;
    background: #edf3ff;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 23px;
}

.metric-label {
    font-size: 10px;
    color: #64738d !important;
    font-weight: 800;
    letter-spacing: 1px;
}

.metric-value {
    font: 800 19px Manrope, sans-serif;
    color: #12264c !important;
    margin-top: 4px;
}

.metric-note {
    font-size: 11px;
    color: #687894 !important;
}

/* COLLEGE CARDS */

.college-card {
    background: white;
    border: 1px solid #dfe7f3;
    border-radius: 16px;
    padding: 20px;
    min-height: 225px;
    box-shadow: 0 4px 15px #18355f08;
}

.college-card h3 {
    font: 800 16px Manrope, sans-serif;
    color: #17294b !important;
    margin: 12px 0;
}

.college-card p {
    font-size: 12px;
    color: #61718d !important;
    line-height: 1.8;
}

/* INFORMATION CARDS */

.info-line {
    font-size: 13px;
    color: #344663 !important;
    line-height: 2;
    white-space: pre-line;
}

.info-card {
    background: white;
    border: 1px solid #dfe7f3;
    border-radius: 16px;
    padding: 23px;
    margin: 12px 0;
}

.info-card h3 {
    color: #14264a !important;
    font-size: 19px;
    font-weight: 800;
}

/* QUICK ENQUIRY BAR */

.quick-heading {
    color: #12264c !important;
    font-size: 19px;
    font-weight: 800;
    margin: 20px 0 12px;
}

.quick-note {
    background: linear-gradient(100deg, #102b68, #225be7);
    color: white !important;
    border-radius: 13px;
    padding: 15px 20px;
    margin: 14px 0;
    font-size: 14px;
    font-weight: 600;
}

.quick-note * {
    color: white !important;
}

/* BUTTONS */

.stButton > button {
    border-radius: 11px !important;
    font-weight: 700 !important;
    color: #2058d9 !important;
    border: 1px solid #d7e2f5 !important;
    background: white !important;
    min-height: 43px;
}

.stButton > button:hover {
    background: #225be7 !important;
    color: white !important;
    border-color: #225be7 !important;
}

/* INPUTS */

.stTextInput input,
.stTextArea textarea,
[data-testid="stChatInput"] textarea {
    color: #17294b !important;
    -webkit-text-fill-color: #17294b !important;
    background: white !important;
}

.stTextInput input::placeholder,
[data-testid="stChatInput"] textarea::placeholder {
    color: #77869e !important;
    -webkit-text-fill-color: #77869e !important;
    opacity: 1 !important;
}

/* CHAT */

[data-testid="stChatMessage"] {
    background: white !important;
    border: 1px solid #e1e8f3 !important;
    border-radius: 14px !important;
}

[data-testid="stChatMessage"] * {
    color: #17294b !important;
    opacity: 1 !important;
}

/* ALERTS AND TABLES */

[data-testid="stAlert"] {
    border-radius: 12px !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 12px;
    overflow: hidden;
}

.muted {
    color: #657590 !important;
    font-size: 12px;
}

.footer {
    color: #7887a0 !important;
    font-size: 10px;
    padding-top: 25px;
    text-align: center;
}

a {
    color: #2058d9 !important;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 8. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown("""
    <div class="brand">
        <div class="brand-icon">🎓</div>
        <div class="brand-title">CampusConnect</div>
        <div class="brand-sub">MULTI-COLLEGE HELPDESK</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="side-label">NAVIGATION</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "College Home",
            "Enquiry Centre",
            "Chat Assistant",
            "Compare Colleges",
            "College Directory",
        ],
        key="page_nav",
        label_visibility="collapsed"
    )

    st.markdown(
        '<hr style="border-color:#29416e;margin:20px 0;">'
        '<div class="side-label">SELECT INSTITUTE</div>',
        unsafe_allow_html=True
    )

    college_keys = list(COLLEGES.keys())

    if "sidebar_college_widget" not in st.session_state:
        st.session_state.sidebar_college_widget = current_key

    current_key = st.selectbox(
        "Choose college",
        college_keys,
        format_func=lambda k: COLLEGES[k]["short"],
        key="sidebar_college_widget",
        on_change=sync_college
    )

    st.session_state.active_college_key = current_key
    current = COLLEGES[current_key]

    st.markdown(
        f"""
        <div style="margin-top:15px;color:#e5efff!important;
                    font-size:12px;line-height:2;">
            📍 {safe(current.get("city", "Jabalpur"))}<br>
            📚 {len(current.get("courses", []))} programme entries
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("""
    <div style="margin-top:35px;padding:18px;
                border:1px solid #29416e;border-radius:15px;
                text-align:center;">
        <div style="font-size:32px;">📚</div>
        <b style="color:white!important;">Empowering Students</b>
        <p style="color:#c5d8ff!important;font-size:11px;">
            Instant college information, anytime 💙
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="margin-top:25px;text-align:center;
                font-size:10px;color:#a5bce5!important;">
        NLP LAB PROJECT · 2026–27
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# 9. REUSABLE DASHBOARD COMPONENTS
# ============================================================

def hero(title, subtitle):

    st.markdown(
        f"""
        <div class="hero">
            <small>🎓 CAMPUSCONNECT · JABALPUR</small>
            <h1>{safe(title)}</h1>
            <p>{safe(subtitle)}</p>
            <span class="tag">
                ✦ College-specific information · NLP-powered enquiry
            </span>
        </div>
        """,
        unsafe_allow_html=True
    )


def metric_row():

    a, b, c = st.columns(3)

    values = [
        (
            a, "🏫", "SELECTED INSTITUTE",
            current["short"], "College profile loaded"
        ),
        (
            b, "📘", "PROGRAMMES",
            str(len(current.get("courses", []))),
            "Listed course entries"
        ),
        (
            c, "🧠", "NLP ENGINE",
            "TF-IDF", "Cosine similarity matching"
        ),
    ]

    for col, icon, label, value, note in values:

        with col:

            st.markdown(
                f"""
                <div class="card metric">
                    <div class="metric-icon">{icon}</div>
                    <div>
                        <div class="metric-label">{label}</div>
                        <div class="metric-value">{safe(value)}</div>
                        <div class="metric-note">{note}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )


# ============================================================
# 10. CATEGORY INFORMATION DISPLAY
# ============================================================

def show_category(category):

    answer = category_answer(current, category)

    st.markdown(
        f"""
        <div class="info-card">
            <h3>{CATEGORY_ICONS[category]} {safe(category)}</h3>
            <div class="info-line">
                {safe(answer)}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if category in (
        "Admissions",
        "Fees",
        "Hostel",
        "Placements",
        "Scholarships"
    ):

        st.warning(
            "Please confirm current-year figures, eligibility, "
            "availability and deadlines directly with the institute. "
            "This academic prototype does not invent unverified details."
        )

    website = current.get("website", "")

    if website:
        st.markdown(
            f"**Official source:** [{safe(website)}]({website})"
        )


# ============================================================
# 11. COLLEGE HOME PAGE
# ============================================================

if page == "College Home":

    hero(
        "Your college. Your answers.",
        "Choose a Jabalpur institute and explore admissions, courses, "
        "fees, facilities and placements from one place."
    )

    metric_row()

    st.markdown(
        '<div class="quick-heading">🏛️ Choose an institute</div>',
        unsafe_allow_html=True
    )

    cols = st.columns(3)

    for col, key in zip(cols, COLLEGES.keys()):

        college = COLLEGES[key]

        with col:

            st.markdown(
                f"""
                <div class="college-card">
                    <div style="font-size:30px;">🏫</div>
                    <h3>{safe(college["name"])}</h3>
                    <p>📍 {safe(college.get("address", "Jabalpur"))}</p>
                    <div class="muted">
                        Official college information and enquiry options
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.button(
                "Explore this college →",
                key=f"explore_{key}",
                use_container_width=True,
                on_click=explore_college,
                args=(key,)
            )

    st.markdown(
        """
        <div class="quick-note">
            💡 Select an institute or click Explore This College.
            Its information will automatically open in the Enquiry Centre.
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 12. ENQUIRY CENTRE
# ============================================================

elif page == "Enquiry Centre":

    hero(
        current["short"] + " Enquiry Centre",
        "Explore college-specific information through the enquiry options."
    )

    metric_row()

    categories = list(CATEGORY_INFO.keys())

    st.markdown(
        '<div class="quick-heading">What would you like to know?</div>',
        unsafe_allow_html=True
    )

    st.selectbox(
        "Select an enquiry topic",
        categories,
        key="selected_category"
    )

    chosen = st.session_state.selected_category

    show_category(chosen)

    st.markdown(
        '<div class="quick-heading">⚡ Quick Enquiry Topics</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="quick-note">
            Select any topic below to instantly view its information
            for your selected college.
        </div>
        """,
        unsafe_allow_html=True
    )

    cols = st.columns(3)

    for i, category in enumerate(categories):

        with cols[i % 3]:

            st.button(
                f"{CATEGORY_ICONS[category]} {category}",
                key=f"cat_{category}",
                use_container_width=True,
                on_click=select_category,
                args=(category,)
            )


# ============================================================
# 13. CHAT ASSISTANT
# ============================================================

elif page == "Chat Assistant":

    hero(
        "Ask your college anything.",
        f"CampusConnect is currently answering for {current['name']}."
    )

    metric_row()

    faqs = make_faqs(current)
    vectorizer, matrix = build_index(faqs)

    chat_key = f"messages_{current_key}"

    if chat_key not in st.session_state:

        st.session_state[chat_key] = [
            {
                "role": "assistant",
                "content": (
                    f"Hello! I am CampusConnect for {current['short']}. "
                    "Ask me about admissions, courses, fees, "
                    "scholarships, hostel, placements or contact details."
                )
            }
        ]

    left, right = st.columns([1.8, 1], gap="large")

    with left:

        st.markdown(
            '<div class="quick-heading">💬 Chat with College Assistant</div>',
            unsafe_allow_html=True
        )

        if st.button("🗑 Clear Conversation", key="clear_chat"):

            st.session_state[chat_key] = [
                {
                    "role": "assistant",
                    "content": f"Hello! I am CampusConnect for {current['short']}. How can I help?"
                }
            ]

            st.rerun()

        box = st.container(height=420, border=True)

        with box:

            for message in st.session_state[chat_key]:

                with st.chat_message(
                    message["role"],
                    avatar="🎓" if message["role"] == "assistant" else "🙂"
                ):

                    st.markdown(message["content"])

        prompt = st.chat_input(
            f"Ask something about {current['short']}..."
        )

        if prompt:

            st.session_state[chat_key].append({
                "role": "user",
                "content": prompt
            })

            answer, score, matched = answer_query(
                prompt,
                faqs,
                vectorizer,
                matrix
            )

            st.session_state[chat_key].append({
                "role": "assistant",
                "content": answer
            })

            st.session_state["last_score"] = (
                score,
                matched["category"] if matched else "No match"
            )

            st.rerun()

        if "last_score" in st.session_state:

            with st.expander("🧠 View NLP Matching Details"):

                score, category = st.session_state["last_score"]

                st.write(f"Matched category: **{category}**")
                st.write(f"Cosine similarity: **{score:.3f}**")

                st.caption(
                    "Similarity score is not a probability."
                )

    with right:

        st.markdown(
            '<div class="quick-heading">⚡ Ask a Quick Question</div>',
            unsafe_allow_html=True
        )

        quick_questions = {
            "Admission process": "How can I get admission?",
            "Available courses": "Which courses are available?",
            "Fee structure": "What is the fee structure?",
            "Scholarships": "Are scholarships available?",
            "Hostel facility": "Is hostel available?",
            "Placement details": "What are the placement details?",
            "College address": "What is the college address?",
            "Contact number": "Give me contact number and email.",
        }

        for label, question in quick_questions.items():

            if st.button(
                label,
                key=f"quick_{label}",
                use_container_width=True
            ):

                st.session_state[chat_key].append({
                    "role": "user",
                    "content": question
                })

                answer, score, matched = answer_query(
                    question,
                    faqs,
                    vectorizer,
                    matrix
                )

                st.session_state[chat_key].append({
                    "role": "assistant",
                    "content": answer
                })

                st.session_state["last_score"] = (
                    score,
                    matched["category"] if matched else "No match"
                )

                st.rerun()

        phones = current.get("phone", [])

        if isinstance(phones, str):
            phones = [phones]

        st.markdown(
            f"""
            <div class="info-card">
                <h3>📞 Official Contact</h3>
                <p class="info-line">
                    {safe(", ".join(phones))}
                </p>
                <p class="info-line">
                    {safe(current.get("email", "Not listed"))}
                </p>
                <a href="{safe(current.get("website", "#"))}"
                   target="_blank">
                    Visit Official Website ↗
                </a>
            </div>
            """,
            unsafe_allow_html=True
        )


# ============================================================
# 14. COMPARE COLLEGES
# ============================================================

elif page == "Compare Colleges":

    hero(
        "Compare Jabalpur Colleges",
        "Compare institutes included in the CampusConnect demonstration."
    )

    rows = []

    for college in COLLEGES.values():

        phones = college.get("phone", [])

        if isinstance(phones, str):
            phones = [phones]

        rows.append({
            "Institute": college["name"],
            "Location": college.get("address", "Not listed"),
            "Programme Entries": len(college.get("courses", [])),
            "Phone": " / ".join(phones),
            "Email": college.get("email", "Not listed"),
            "Website": college.get("website", "Not listed"),
        })

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Programme-entry counts are not rankings and do not indicate "
        "college quality. Verify current information with each institute."
    )


# ============================================================
# 15. COLLEGE DIRECTORY
# ============================================================

elif page == "College Directory":

    hero(
        "College Directory",
        "Explore the profiles and official enquiry links of Jabalpur institutes."
    )

    for key, college in COLLEGES.items():

        with st.expander(
            f"🏫 {college['name']}",
            expanded=(key == current_key)
        ):

            st.write("**Address:**", college.get("address", "Not listed"))

            phones = college.get("phone", [])

            if isinstance(phones, str):
                phones = [phones]

            st.write("**Phone:**", ", ".join(phones))
            st.write("**Email:**", college.get("email", "Not listed"))
            st.write("**Website:**", college.get("website", "Not listed"))

            website = college.get("website", "")
            contact_page = college.get("contact_page", "")

            if website:
                st.markdown(f"[Open Official Website]({website})")

            if contact_page:
                st.markdown(f"[Open Contact Page]({contact_page})")

            st.write("**Programmes Listed:**")

            for course in college.get("courses", []):
                st.write("•", course)

            if st.button(
                "Explore this institute",
                key=f"directory_{key}"
            ):
                explore_college(key)
                st.rerun()


# ============================================================
# 16. FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        CampusConnect · Multi-College Enquiry Chatbot using NLP
        <br>
        NLP LAB PROJECT · 2026–27
        <br>
        Academic Prototype · Verify current details with each institute
    </div>
    """,
    unsafe_allow_html=True
)

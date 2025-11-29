import streamlit as st
import json
import os
import sys
from dotenv import load_dotenv
import uuid
from datetime import datetime

# PATH FIX — ensure Python finds "src/"

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

print("🔧 Project root added to sys.path:", PROJECT_ROOT)

# IMPORT INTERNAL MODULES

from src.medibot_agent_v2 import build_medibot_agent, load_user_history
from src.data_loader import load_youtube_video
from src.text_preprocessing import process_transcript
from src.embeddings_utils import store_embeddings

# VIDEO INDEX

VIDEO_INDEX_PATH = os.path.join(PROJECT_ROOT, "data", "evaluation", "video_index.json")
os.makedirs(os.path.dirname(VIDEO_INDEX_PATH), exist_ok=True)

def load_video_index():
    if not os.path.exists(VIDEO_INDEX_PATH):
        return {}
    return json.load(open(VIDEO_INDEX_PATH, "r"))

def save_video_index(idx):
    with open(VIDEO_INDEX_PATH, "w") as f:
        json.dump(idx, f, indent=4)

# Load environment
load_dotenv()

# STREAMLIT PAGE CONFIG

st.set_page_config(
    page_title="Medibot – Medical Assistant",
    page_icon="🩺",
    layout="centered"
)

# SESSION STATE

if "user_id" not in st.session_state:
    st.session_state.user_id = str(uuid.uuid4())

if "agent" not in st.session_state:
    st.session_state.agent = build_medibot_agent(
        target_language="English",
        user_id=st.session_state.user_id
    )

if "last_answer" not in st.session_state:
    st.session_state.last_answer = None

agent = st.session_state.agent

# HEADER

st.markdown("""
<h1 style='text-align: center;
font-family: "Georgia", serif;
color: #C8E4B2;
text-shadow: 0 0 12px rgba(200, 228, 178, 0.25);'>
Medibot – <span style="color:#F9F9F9;">AI Medical Assistant</span>
</h1>
""", unsafe_allow_html=True)

# CUSTOM CSS STYLING

st.markdown("""
<style>

/* Import modern serif for titles */
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&display=swap');


/* ================================
   GLOBAL FONT & COLOR PALETTE
================================ */
html, body, [class*="css"] {
    font-family: "Georgia", serif;
    color: #EDEDED;
}

/* Headers use Playfair Display for elegance */
h1, h2, h3, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
    font-family: "Playfair Display", "Georgia", serif !important;
    font-weight: 700 !important;
    letter-spacing: 0.4px;
    color: #C8E4B2;
}


/* ================================
   INPUT FIELDS (Ask section)
================================ */
textarea, input[type="text"] {
    border: 1px solid #555 !important;
    border-radius: 10px !important;
    background-color: #1E1E1E !important;
    color: #EAEAEA !important;
    padding: 10px;
    font-family: "Georgia", serif;
    font-size: 16px;
    transition: all 0.3s ease;
}
textarea:hover, input[type="text"]:hover,
textarea:focus, input[type="text"]:focus {
    border: 1px solid #C8E4B2 !important;
    box-shadow: 0 0 8px rgba(200, 228, 178, 0.3);
    outline: none !important;
}

/* ================================
   MAIN "Ask Medibot" BUTTON
================================ */
div.stButton > button {
    background-color: #C8E4B2;
    color: #1E1E1E;
    border: none;
    border-radius: 10px;
    padding: 10px 24px;
    font-family: "Georgia", serif;
    font-weight: 600;
    font-size: 15px;
    transition: all 0.25s ease-in-out;
    box-shadow: 0 0 10px rgba(200, 228, 178, 0.2);
}

/* Hover effect */
div.stButton > button:hover {
    background-color: #A8D08D;
    box-shadow: 0 0 16px rgba(200, 228, 178, 0.45);
    color: #000;
}

/* Subtle pulse animation */
@keyframes pulse {
    0% { box-shadow: 0 0 0px rgba(200, 228, 178, 0.3); }
    50% { box-shadow: 0 0 12px rgba(200, 228, 178, 0.5); }
    100% { box-shadow: 0 0 0px rgba(200, 228, 178, 0.3); }
}
div.stButton > button {
    animation: pulse 3s infinite;
}

/* ================================
   SIDEBAR STYLING
================================ */
section[data-testid="stSidebar"] {
    background-color: #1E1E1E;
}

/* Sidebar headings */
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    font-family: "Georgia", serif;
    color: #EDEDED;
    font-weight: 600;
    text-shadow: none;
}

/* Sidebar buttons */
section[data-testid="stSidebar"] div.stButton > button {
    background-color: #2A2A2A;
    color: #EAEAEA;
    border: 1px solid #C8E4B2;
    border-radius: 10px;
    transition: all 0.25s ease-in-out;
    font-family: "Georgia", serif;
}
section[data-testid="stSidebar"] div.stButton > button:hover {
    background-color: #C8E4B2;
    color: #000;
}

/* ================================
   ASK SECTION WRAPPER (subtle glass look)
================================ */
.ask-section {
    background: transparent;
    border: none;
    padding: 0;
    margin-top: 20px;
}

/* ================================
   FOOTER (unified style)
================================ */
.footer {
    text-align: center;
    color: #BEBEBE;
    font-family: "Georgia", serif;
    font-size: 14px;
    margin-top: 50px;
}
hr.footer-line {
    border: none;
    height: 1px;
    background: linear-gradient(90deg, rgba(255,255,255,0) 0%, rgba(200,228,178,0.6) 50%, rgba(255,255,255,0) 100%);
    margin-top: 40px;
    margin-bottom: 8px;
}
            
* {
    text-shadow: none !important;
}
            
/* Remove glowing borders and shadows globally */
input, textarea, button, select {
    box-shadow: none !important;
    outline: none !important;
}

/* Disable hover glow on inputs */
input:hover, textarea:hover, input:focus, textarea:focus {
    box-shadow: none !important;
    border-color: #C8E4B2 !important;
}

/* Remove hover glow on main Ask Medibot button */
div.stButton > button {
    box-shadow: none !important;
}

/* Keep sidebar buttons subtle */
section[data-testid="stSidebar"] div.stButton > button {
    box-shadow: none !important;
}

</style>
""", unsafe_allow_html=True)

# SIDEBAR - MEMORY + VIDEO TOOLS

with st.sidebar:

    # MEMORY SECTION
    st.markdown("## 🧠 Medical History Summary")

    if st.button("🔍 Show stored medical history"):
        history = load_user_history(st.session_state.user_id)

        if not history:
            st.info("No medical history stored yet.")
        else:
            summary = agent.summarize_memory_in_language(
                st.session_state.get("last_language", "English")
            )
            st.markdown("### 🩺 Summary")
            st.markdown(summary)

    if st.button("🗑️ Reset medical history"):
        memory_path = os.path.join(
            PROJECT_ROOT, "data", "user_history",
            f"{st.session_state.user_id}.json"
        )
        with open(memory_path, "w") as f:
            f.write(json.dumps({"symptoms": [], "conditions": [], "other": []}))
        st.success("Medical memory has been reset.")

    st.markdown("---")

    # VIDEO UPLOAD SECTION
    st.markdown("## 📥 Add New Medical Video")

    video_url = st.text_input("YouTube video URL", key="video_url")

    if st.button("Upload video to index"):
        if not video_url.strip():
            st.error("Please enter a valid YouTube URL.")
            st.stop()

        # Extract YT video ID
        if "v=" in video_url:
            video_id = video_url.split("v=")[-1].split("&")[0]
        else:
            st.error("Invalid YouTube URL.")
            st.stop()

        # Download Transcript + Metadata
        with st.spinner("Downloading video transcript..."):
            transcript, meta = load_youtube_video(video_url)

        if transcript is None:
            st.error("❌ Could not fetch transcript.")
            st.stop()

        title = meta.get("title") or "Untitled Video"

        # Save raw transcript
        raw_path = f"{PROJECT_ROOT}/data/raw/{video_id}.txt"
        with open(raw_path, "w") as f:
            f.write(transcript)

        # Process transcript -> chunks
        raw_chunks = process_transcript(transcript)

        # ensure each chunk is a clean string
        chunks = [
            c if isinstance(c, str) else " ".join(c)
            for c in raw_chunks
        ]

        processed_path = f"{PROJECT_ROOT}/data/processed/{video_id}_chunks.txt"
        with open(processed_path, "w") as f:
            for c in chunks:
                f.write(c + "\n\n")

        # Convert chunks to LangChain Documents
        from langchain_core.documents import Document

        docs = [
            Document(
                page_content=c,
                metadata={
                    "video_id": video_id,
                    "title": title,
                    "source": "youtube"
                }
            )
            for c in chunks
        ]

        # Upload embeddings to Pinecone 
        with st.spinner("Embedding & storing in Pinecone..."):
            store_embeddings(
                docs,
                video_id=video_id,
                index_name="medibot-youtube"
            )

        #  Update local video index
        idx = load_video_index()
        idx[video_id] = {
            "title": title,
            "youtube_url": video_url,
            "video_id": video_id,
            "channel": meta.get("channel", "Unknown"),
            "publish_date": meta.get("publish_date", "Unknown"),
            "added": str(datetime.now())
        }
        save_video_index(idx)

        st.success(f"🎉 Video added: {title}")
        st.info("You can now ask Medibot questions about this video.")

    st.markdown("---")

    # VIDEO SELECTOR 
    st.markdown("## 🎬 Select Video for Q&A")

    video_db = load_video_index()

    if video_db:
        titles = {
            vid: info.get("title", "Untitled Video")
            for vid, info in video_db.items()
        }

        selected_id = st.selectbox(
            "Choose a video:",
            list(titles.keys()),
            format_func=lambda x: titles[x]
        )

        if st.button("Use this video"):
            agent.set_video(selected_id)
            st.success(f"Using video: {titles[selected_id]}")
    else:
        st.info("No videos uploaded yet.")

# MAIN CHAT UI

st.markdown("""
<h3 style='
font-family: "Georgia", serif;
font-weight: 600;
color: #EAEAEA;
font-size: 22px;
margin-top: 1.8em;
margin-bottom: 0.5em;
border-bottom: 2px solid #C8E4B2;
display: inline-block;
padding-bottom: 4px;
letter-spacing: 0.3px;
'>
Enter your <span style="color:#C8E4B2;">medical question</span>:
</h3>
""", unsafe_allow_html=True)

# START floating panel
st.markdown('<div class="ask-section">', unsafe_allow_html=True)

query = st.text_input(
    "Medical Question",
    placeholder="e.g., I have chest pain and dizziness…",
    label_visibility="collapsed"
)

if st.button("Ask Medibot"):
    if not query.strip():
        st.warning("Please type a medical question.")
    else:
        with st.spinner("Analyzing medically..."):
            response = agent.run(query)

        # Save answer so sidebar usage doesn't erase output
        st.session_state.last_answer = response

st.markdown("</div>", unsafe_allow_html=True)

# SHOW RESPONSE

if st.session_state.last_answer:
    st.markdown("""
<div style="
    background: rgba(200, 228, 178, 0.04);
    border-left: 4px solid #C8E4B2;
    padding: 10px 18px;
    border-radius: 8px;
    margin-top: 25px;
    margin-bottom: 10px;
">
<h3 style="
    font-family: 'Georgia', serif;
    color: #C8E4B2;
    font-weight: 700;
    font-size: 1.25rem;
    margin: 0;">
🩺 Medibot Response
</h3>
</div>
""", unsafe_allow_html=True)

    st.markdown(st.session_state.last_answer, unsafe_allow_html=True)

# FOOTER

st.markdown(
    """
    <div class="footer">
        <hr class="footer-line">
        <span style="color:#C8E4B2; font-weight:bold;">Medibot</span> — Retrieval-Augmented Generation for medical understanding • Powered by GPT-4o × LangChain × Pinecone
    </div>
    """,
    unsafe_allow_html=True
)
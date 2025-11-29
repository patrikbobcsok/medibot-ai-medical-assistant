
# MEDIBOT AGENT v2 — STREAMLIT APP AGENT (FULL VERSION)

import os
import json
from typing import Dict, Any
from dotenv import load_dotenv

from langchain.memory import ConversationBufferMemory
from langchain_openai import ChatOpenAI

from src.rag_pipeline import connect_pinecone, get_retriever

# GLOBAL PATHS

load_dotenv()

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_DIR, "data")

# per-user memory directory
USER_HISTORY_DIR = os.path.join(DATA_DIR, "user_history")
os.makedirs(USER_HISTORY_DIR, exist_ok=True)

# PER-USER MEMORY FUNCTIONS

def load_user_history(user_id: str):
    """Load medical history for THIS specific user."""
    path = os.path.join(USER_HISTORY_DIR, f"{user_id}.json")

    if not os.path.exists(path):
        return {"symptoms": [], "conditions": [], "other": []}

    with open(path, "r") as f:
        return json.load(f)


def save_user_history(user_id: str, data: Dict[str, Any]):
    """Save updated medical history for THIS specific user."""
    path = os.path.join(USER_HISTORY_DIR, f"{user_id}.json")

    with open(path, "w") as f:
        json.dump(data, f, indent=4)

# BASIC UTILITIES

def clean_markdown(text: str):
    return text.strip() if text else ""

def detect_language(query: str, llm: ChatOpenAI) -> str:
    """Auto language detection with strict allowed list."""
    detect_prompt = """
Detect the user's language.

Return ONLY:
English
German
Spanish
French
Romanian

If unclear, return English.
"""

    lang = llm.invoke([
        {"role": "system", "content": detect_prompt},
        {"role": "user", "content": query}
    ]).content.strip()

    allowed = ["English", "German", "Spanish", "French", "Romanian"]
    return lang if lang in allowed else "English"


def is_strong_medical_question(query: str, llm: ChatOpenAI) -> bool:
    """Strict classifier: only medical allowed."""
    system_prompt = """
Classify the text as MEDICAL or NON_MEDICAL.

Return ONLY:
MEDICAL
NON_MEDICAL
"""
    out = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query}
    ]).content.strip().upper()

    return out == "MEDICAL"

# CONTEXT QUALITY

def evaluate_context_quality(query, docs, llm):
    if not docs:
        return "EMPTY"

    ctx = "\n\n".join([d.page_content for d in docs])
    score = llm.invoke([
        {"role": "system", "content": "Rate: STRONG, WEAK, EMPTY"},
        {"role": "user", "content": f"User question: {query}\nContext:\n{ctx}"}
    ]).content.upper()

    if "STRONG" in score:
        return "STRONG"
    if "WEAK" in score:
        return "WEAK"
    return "EMPTY"

# RETRIEVAL

def retrieve_context(query, video_id=None):
    """Retrieve chunks from Pinecone and print them for debugging."""
    index = "medibot-youtube"
    ql = query.lower()

    if video_id and any(x in ql for x in ["video", "lecture", "summarize"]):
        docs = get_retriever(index, namespace=video_id).invoke(query)
        mode = "LOCAL"
    else:
        docs = get_retriever(index, namespace="all_videos").invoke(query)
        mode = "GLOBAL"

    print("\n📄 Retrieved Chunks:")
    if not docs:
        print("❌ No chunks returned\n")
    else:
        for i, d in enumerate(docs, 1):
            print(f"\n--- Chunk {i} ---")
            print(d.page_content[:500])
            print("----------------------")

    return docs, mode

# AGENT BUILDER

def build_medibot_agent(target_language="English", autodetect=True, user_id="default"):

    # Conversation memory (chat history only)
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    llm        = ChatOpenAI(model="gpt-4o", temperature=0)
    llm_reason = ChatOpenAI(model="gpt-4o", temperature=0)
    llm_extra  = ChatOpenAI(model="gpt-4o", temperature=0)

    connect_pinecone("medibot-youtube")
    current_video_id = {"id": None}

    # STORE PER-USER MEDICAL FACT

    def store_user_fact(key, item):
        history = load_user_history(user_id)

        if key not in history:
            history[key] = []

        if item not in history[key]:
            history[key].append(item)

        save_user_history(user_id, history)

    # MEMORY EXTRACTION
    
    def auto_store_memory(query):
        prompt = f"""
Extract medical facts ABOUT THE USER.

TEXT:
{query}

Return strictly:
{{
  "symptoms": [],
  "conditions": [],
  "other": []
}}
"""
        try:
            raw = llm_extra.invoke(prompt).content
            raw = raw.replace("```json", "").replace("```", "").strip()
            data = json.loads(raw)

            for key, items in data.items():
                if isinstance(items, list):
                    for item in items:
                        store_user_fact(key, item)
        except:
            pass

    # MAIN MEDICAL ANSWER
   
    def generate_medical_answer(query, lang):

        # Allow ALL questions if a video is selected
        
        if current_video_id["id"] not in [None, "", "none"]:
            allow_non_medical = True
        else:
            allow_non_medical = False

        # SAFETY FILTER: only block if NO VIDEO chosen
        
        if not allow_non_medical:
            if not is_strong_medical_question(query, llm):
                return "⚠️ I only answer medical questions."

        # Normal RAG Pipeline
        
        docs, mode = retrieve_context(query, current_video_id["id"])
        quality = evaluate_context_quality(query, docs, llm_reason)
        ctx = "\n\n".join([d.page_content for d in docs]) if docs else ""

        # STRONG → use ONLY RAG
        if quality == "STRONG":
            prompt = f"""
Use ONLY the context.

Context:
{ctx}

Question: {query}
Language: {lang}
"""
            return llm.invoke(prompt).content

        # WEAK → context + medicine
        if quality == "WEAK":
            prompt = f"""
Use the context AND real medical knowledge.

Context:
{ctx}

Question: {query}
Language: {lang}
"""
            return llm.invoke(prompt).content

        # EMPTY → fallback to medical or general answer
        prompt = f"""
Provide a helpful answer.

Context:
{ctx}

Question: {query}
Language: {lang}
"""
        return llm.invoke(prompt).content

    # EXTRAS
    
    def add_extras(query, answer, lang):
        prompt = f"""
Add EXTRA INFO:

• Recommendations  
• Prevention  
• One follow-up question  
• One fun medical fact  

STRICT MEDICAL.
NO NAMES.

Answer:
{answer}

Language: {lang}
"""
        extra = llm_extra.invoke(prompt).content

        gpt_label = (
            "🧠 *Generated by GPT — this section contains additional medical reasoning "
            "not found in the creator's Pinecone index.*\n\n"
        )

        return (
    answer
    + """
    <div style="
        background: rgba(200, 228, 178, 0.05);
        border-left: 4px solid #C8E4B2;
        padding: 10px 18px;
        border-radius: 8px;
        margin-top: 40px;
        margin-bottom: 10px;
    ">
    <h3 style="
        font-family: 'Georgia', serif;
        color: #C8E4B2;
        font-weight: 700;
        font-size: 1.25rem;
        margin: 0;">
    🧩 Extra Information
    </h3>
    </div>
    <p style="font-style: italic; color: #BBBBBB; margin-top: 8px;">
    🧠 Generated by GPT — this section contains additional medical reasoning not found in the creator's Pinecone index.
    </p>
    """ 
    + extra
)

    # PUBLIC AGENT CLASS
    
    class Medibot:
        def __init__(self):
            self.current_video_id = None
            self.user_id = user_id

        def set_video(self, vid):
            self.current_video_id = vid
            current_video_id["id"] = vid

        def run(self, query):

            # detect language
            lang = detect_language(query, llm) if autodetect else target_language

            # store last language for UI
            try:
                import streamlit as st
                st.session_state.last_language = lang
            except:
                pass

            print("\n==============================")
            print("[USER QUERY]  →", query)
            print("[LANGUAGE]    →", lang)
            print("[VIDEO MODE]  →", self.current_video_id)
            print("==============================")

            # store memory entry
            memory.chat_memory.add_user_message(query)
            auto_store_memory(query)

            # retrieve ALL docs first (global)
            docs, mode = retrieve_context(query, None)

            # filter results to only the selected video
            if self.current_video_id:
                docs = [
                    d for d in docs
                    if d.metadata.get("video_id") == self.current_video_id
                ]

            # RAG badge
            rag_badge = (
                "🧠 **RAG Used (from Pinecone index)**"
                if docs else
                "✨ **No RAG found — using OpenAI medical expertise**"
            )

            # generate medical answer
            answer = generate_medical_answer(query, lang)

            # safety return
            if answer.startswith("⚠️"):
                memory.chat_memory.add_ai_message(answer)
                return clean_markdown(answer)

            # add extra info
            final = rag_badge + "\n\n" + add_extras(query, answer, lang)

            memory.chat_memory.add_ai_message(final)
            return clean_markdown(final)

        def summarize_memory_in_language(self, lang: str):

            history = load_user_history(self.user_id)

            if not history:
                return "No stored medical history yet."

            prompt = f"""
Summarize the user's long-term medical memory in clear {lang}.
Do NOT invent anything.

Memory:
{json.dumps(history, indent=4)}
"""
            return llm_extra.invoke(prompt).content

    return Medibot()

__all__ = ["build_medibot_agent", "load_user_history", "save_user_history"]
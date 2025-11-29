"""
medibot_agent.py — Hybrid strict + fallback logic for Medibot

Priority system:
1. Handling conversation-memory questions
2. Using local RAG for video-specific questions
3. Using global RAG for general medical questions
4. Falling back to GPT for medical-only answers when RAG has no context
5. Blocking non-medical questions
"""

import os
from dotenv import load_dotenv

from langchain.memory import ConversationBufferMemory
from langchain_openai import ChatOpenAI

from src.rag_pipeline import get_retriever, connect_pinecone

load_dotenv()

# 🔍 Checking whether a question is medical
def is_medical_question(text: str, allow_video=False) -> bool:
    non_medical = [
        "car", "plane", "airplane", "engine",
        "sports", "football", "soccer",
        "bitcoin", "crypto",
        "computer", "laptop", "iphone",
        "movie", "music", "book",
        "politics", "economy"
    ]

    # Allowing video questions explicitly
    if allow_video and "video" in text.lower():
        return True

    return not any(word in text.lower() for word in non_medical)

# 🔧 Building the Medibot agent
def build_medibot_agent(target_language: str = "English"):

    # Initializing conversation memory for keeping chat history
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )

    # Connecting to the Pinecone index
    connect_pinecone("medibot-youtube")

    # Creating the global retriever (all videos)
    global_ret = get_retriever("medibot-youtube", namespace="all_videos")

    # Storing the active local video namespace
    current_video_id = {"id": None}

    # Initializing LLM models
    llm_rag = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    llm_medical_fallback = ChatOpenAI(model="gpt-4o-mini", temperature=0)


    # 📚 Attempting a RAG answer using a given retriever
    def answer_from_retriever(retriever, query: str):
        docs = retriever.invoke(query)

        # Returning None when RAG has no documents
        if not docs:
            return None

        # Building the context string
        context = "\n\n".join(d.page_content for d in docs)

        # Defining strict RAG instructions
        system_msg = (
            "You are Medibot, an AI medical assistant. "
            "You MUST answer ONLY using the context below. "
            "If the answer is not clearly contained in the context, "
            "respond exactly: 'NO_CONTEXT'."
        )

        # Preparing the full prompt
        prompt = (
            f"{system_msg}\n\n"
            f"Target language: {target_language}\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}"
        )

        # Running the LLM
        response = llm_rag.invoke(prompt).content
        return response

    # 🤖 Public Medibot class
    class Medibot:

        # Handling memory-related questions
        def _handle_memory_question(self, query):
            q = query.lower()

            triggers = [
                "what was the first question",
                "what did i ask first",
                "previous question",
                "repeat my last",
                "what did i say earlier"
            ]

            if not any(t in q for t in triggers):
                return None

            # Collecting earlier user messages
            user_msgs = [
                m.content for m in memory.chat_memory.messages
                if m.type == "human"
            ]

            if not user_msgs:
                return "⚠️ You haven't asked any questions yet."

            return f"You first asked: \"{user_msgs[0]}\""

        # Core execution logic for each query
        def run(self, query: str):

            print("🔎 Query:", query)
            print("📌 Active video:", current_video_id["id"])

            # 1. Handling memory-based questions
            mem = self._handle_memory_question(query)
            if mem:
                memory.chat_memory.add_user_message(query)
                memory.chat_memory.add_ai_message(mem)
                return mem

            # 2. Filtering non-medical questions
            if not is_medical_question(query, allow_video=True):
                return "⚠️ I only answer medical, human-body, or video-related questions."

            q_lower = query.lower()

            # 3. Selecting local RAG when the question targets the video
            video_prompts = [
                "video", "lecture", "this talk",
                "summarize", "summary",
                "explain this video", "tell me about the video",
                "what is it about", "content of the video"
            ]

            use_local = (
                current_video_id["id"] is not None and
                any(t in q_lower for t in video_prompts)
            )

            # 4. Choosing which retriever to use
            if use_local:
                print("🟢 LOCAL RAG TRIGGERED")
                retriever = get_retriever(
                    "medibot-youtube",
                    namespace=current_video_id["id"]
                )
            else:
                print("🟡 GLOBAL RAG TRIGGERED")
                retriever = global_ret

            # 5. Obtaining a RAG-generated answer
            rag_answer = answer_from_retriever(retriever, query)

            # Using fallback if RAG fails or has no context
            if rag_answer in [None, "NO_CONTEXT", "⚠️ I don't have that information in my knowledge base."]:
                print("🔁 RAG failed → using medical fallback LLM")

                fallback_prompt = (
                    "You are Medibot, a strict medical assistant.\n"
                    "Answer ONLY medical, anatomy, physiology, pathology, "
                    "disease, symptom, hormone, or treatment questions.\n"
                    "Do not mention video context.\n\n"
                    f"Target language: {target_language}\n"
                    f"Question: {query}"
                )

                rag_answer = llm_medical_fallback.invoke(fallback_prompt).content

            # Saving messages into memory
            memory.chat_memory.add_user_message(query)
            memory.chat_memory.add_ai_message(rag_answer)

            return rag_answer

        # Setting the active video namespace
        def set_video(self, video_id: str):
            current_video_id["id"] = video_id

        # Exposing message history for UI
        @property
        def messages(self):
            return memory.chat_memory.messages
        
    return Medibot()

import os
import uuid
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from pinecone import Pinecone, ServerlessSpec

from config.config import RAW_DIR, PROCESSED_DIR, RESULTS_DIR

# Loading environment variables from the .env file.
load_dotenv()

# Ensuring all required directories exist before processing or saving data.
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# 🔍 LOADING PRE-PROCESSED TEXT CHUNKS FOR A VIDEO
def load_chunks(video_id: str):
    """
    Loading processed chunks from:
        data/processed/<video_id>_chunks.txt

    Wrapping each chunk into a LangChain Document with metadata={video_id}.
    """
    path = os.path.join(PROCESSED_DIR, f"{video_id}_chunks.txt")

    if not os.path.exists(path):
        raise FileNotFoundError(f"No chunks found for {video_id}")

    with open(path, "r", encoding="utf-8") as f:
        chunks = f.read().strip().split("\n\n")

    return [
        Document(
            page_content=c,
            metadata={"video_id": video_id}
        )
        for c in chunks if c.strip()
    ]


# EMBEDDINGS — GLOBAL + VIDEO-SPECIFIC NAMESPACES
def store_embeddings(docs, video_id, index_name="medibot-youtube"):
    """
    Storing embeddings into TWO namespaces:

      1. "all_videos"      → used for global medical RAG
      2. <video_id>        → used for local video-specific retrieval

    Ensuring strict separation between global and local retrieval.
    """

    # Ensuring Pinecone API key
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise ValueError("❌ Missing PINECONE_API_KEY in environment!")

    pc = Pinecone(api_key=api_key)

    # Creating Pinecone index if missing
    existing = [i["name"] for i in pc.list_indexes()]
    if index_name not in existing:
        print("🪶 Creating Pinecone index (first-time setup)...")
        pc.create_index(
            name=index_name,
            dimension=1536,       # matching OpenAI embedding size
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            ),
        )

    # Connecting to index
    index = pc.Index(index_name)

    # Initializing the OpenAI embedding model
    embed = OpenAIEmbeddings(model="text-embedding-3-small")

    
    # Embedding all chunks
    vectors = []
    for i, doc in enumerate(docs):
        emb = embed.embed_query(doc.page_content)

        vectors.append((
            f"{video_id}_{i}_{uuid.uuid4().hex[:6]}",  # generating unique ID
            emb,
            {"video_id": video_id, "text": doc.page_content}
        ))

    
    # Uploading to GLOBAL namespace
    index.upsert(vectors=vectors, namespace="all_videos")

    
    # Uploading to VIDEO-SPECIFIC namespace
    index.upsert(vectors=vectors, namespace=video_id)

    
    # Logging upload results
    print("📤 Uploaded embeddings:")
    print(f"  → Global namespace: 'all_videos' ({len(vectors)} vectors)")
    print(f"  → Local namespace:  '{video_id}'   ({len(vectors)} vectors)")

    return index

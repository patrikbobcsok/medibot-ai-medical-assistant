"""
text_preprocessing.py — Cleaning and splitting transcripts
into high-quality chunks ready for embedding and retrieval.
"""

import os
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Importing all shared directory paths from the central config file.
from config.config import RAW_DIR, PROCESSED_DIR, RESULTS_DIR

# Ensuring that all required directories exist before processing data.
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# 🧽 Cleaning transcript text
def clean_transcript(text: str) -> str:
    """
    Removing timestamps, filler words, and distracting artifacts
    to make transcripts clean and consistent for embeddings.
    """

    # Removing timestamps like.
    text = re.sub(r"\[\d{2}:\d{2}:\d{2}\]", "", text)

    # Removing non-verbal cues like (Applause), (Music), etc.
    text = re.sub(r"\(.*?\)", "", text)

    # Removing common filler words that carry no semantic meaning.
    fillers = ["uh", "um", "you know", "like", "so yeah", "okay"]
    for f in fillers:
        text = re.sub(rf"\b{f}\b", "", text, flags=re.IGNORECASE)

    # Removing extra spaces to keep the text clean.
    text = re.sub(r"\s+", " ", text).strip()

    return text

# 📥 Loading a raw transcript
def load_transcript(video_id: str):
    """
    Loading a transcript file from data/raw/ using the provided video_id.
    """

    path = os.path.join(RAW_DIR, f"{video_id}.txt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No transcript found for {video_id}")

    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    print(f"📥 Loaded transcript: {path}")
    return text

# ✂️ Splitting transcript into chunks
def split_transcript(text: str, chunk_size=1000, chunk_overlap=200):
    """
    Cleaning and splitting transcript text into overlapping chunks for embedding.
    """

    # Cleaning text before splitting.
    text = clean_transcript(text)

    # Using a sentence-aware recursive splitter for natural chunk boundaries.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", ".", "?", "!"]
    )

    chunks = splitter.split_text(text)
    print(f"✂️ Split into {len(chunks)} cleaned chunks")
    return chunks

# 💾 Saving processed chunks
def save_chunks(video_id: str, chunks):
    """
    Saving processed text chunks into data/processed/ as one file per video.
    """

    path = os.path.join(PROCESSED_DIR, f"{video_id}_chunks.txt")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(chunks))

    print(f"💾 Saved {len(chunks)} chunks to: {path}")

# 🚀 Full preprocessing pipeline
def process_transcript(text: str):
    """
    Processing the raw transcript by:
      1. cleaning the text
      2. splitting into retrieval-ready chunks
      3. saving chunks
      4. returning (video_id, chunks)

    NOTE: video_id is inferred automatically by selecting the
    most recently downloaded transcript from RAW_DIR.
    """

    # Collecting all available transcript files.
    raw_files = [f for f in os.listdir(RAW_DIR) if f.endswith(".txt")]
    if not raw_files:
        raise ValueError("❌ No transcripts found in RAW_DIR. Cannot infer video_id.")

    # Selecting the most recently modified transcript file.
    latest_file = max(
        raw_files,
        key=lambda f: os.path.getmtime(os.path.join(RAW_DIR, f))
    )

    # Extracting video_id from filename.
    video_id = latest_file.replace(".txt", "")

    # Cleaning and splitting transcript text.
    cleaned_chunks = split_transcript(text)

    # Saving processed chunks.
    save_chunks(video_id, cleaned_chunks)

    return video_id, cleaned_chunks
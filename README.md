# 🩺 Medibot — AI Medical Assistant

**Retrieval-Augmented Generation (RAG) + YouTube Transcript Ingestion + Medical Memory**

Medibot is an AI-powered medical assistant that can:

* Answer **medical questions** safely and clearly  
* Use **RAG** (Retrieval-Augmented Generation) on YouTube medical lectures  
* Analyze **context strength** (strong / weak / empty RAG)  
* Store **per-user medical memory**  
* Detect languages automatically  
* Provide extra medical insights (recommendations, prevention, fun fact)  
* Run fully in a **Streamlit web app**

This is my Ironhack Final Project — built with **LangChain, Pinecone, OpenAI GPT-4o, Whisper, Streamlit**.

---

# 🌟 Features

### 🧠 Medical Question Answering (Strict Mode)
* Filters non-medical queries  
* Uses fallback medical LLM when no RAG context exists  
* Ensures safe, medically aligned answers  

### 🔍 RAG Context Quality Detection
* **Strong** → RAG only  
* **Weak** → RAG + medical reasoning  
* **Empty** → medical model only  

### 🎬 YouTube Video Integration
Upload any medical lecture:

1. Fetch transcript  
2. If missing → transcribe with Whisper  
3. Clean and split into chunks  
4. Generate embeddings  
5. Store in **Pinecone** under:
   * global: `all_videos`  
   * local: `<video_id>`  

### 🧠 Per-User Medical Memory
Stored in:

```
data/user_history/<UUID>.json
```

Extracts symptoms, conditions, and relevant context.

### 🌐 Automatic Language Detection
Medibot answers in the user’s language.

---

# 📂 Project Structure

```plaintext
FINAL_PROJECT_AI_YOUTUBE_QA/
│
├── app/
│   └── app.py                    # Full Streamlit application (main UI)
│
├── config/
│   ├── config.py                 # Path management
│   └── config.yaml               # Pinecone settings (index name, namespace)
│
├── data/
│   ├── raw/                      # Raw transcripts + downloaded YouTube metadata
│   ├── processed/                # Cleaned + chunked transcripts ready for embeddings
│   ├── results/
│   ├── evaluation/
│   │   ├── qa_eval.json          # RAG evaluation samples (ground truth vs model)
│   │   └── video_index.json      # Registry of processed YouTube videos
│   └── user_history/             # JSON memory per user
│
├── notebooks/
│   ├── 01_data_and_embeddings.ipynb        # Load → preprocess → chunk → embed → Pinecone
│   ├── 02_transcript_exploration.ipynb     # Cleaning tests + transcript inspection
│   ├── 03_retrieval_and_QA.ipynb           # Global/local RAG pipeline testing
│   ├── 03b_query_testing.ipynb             # Quick experiments 
│   ├── 04_model_evaluation.ipynb           # Context strength evaluation + plots
│
├── reports/            # Space for charts, exported evaluation, plots, etc.
│
├── src/
│   ├── data_loader.py            # YouTube loader + Whisper fallback
│   ├── text_preprocessing.py     # Cleaning + chunking
│   ├── embeddings_utils.py       # Embeddings → Pinecone
│   ├── rag_pipeline.py           # Retrieval pipeline
│   ├── medibot_agent.py          # RAG backend agent
│   ├── medibot_agent_v2.py       # Full app agent (strict medical)
│
├── requirements.txt               # Dependencies
├── environment.yaml               # Conda environment
├── .env                           # API keys (OpenAI, Pinecone)
└── .gitignore                     # Ignored files/folders
```

---

# 📑 Notebook Overview

### 📘 01_data_and_embeddings.ipynb  
* Load YouTube video  
* Download/transcribe transcript  
* Clean text  
* Chunk transcripts  
* Generate embeddings  
* Upload to Pinecone  

---

### 📘 02_transcript_exploration.ipynb  
* Inspect raw transcripts  
* Test cleaning functions  
* Validate chunk splits  
* Remove noise/timestamps  

---

### 📘 03_retrieval_and_QA.ipynb  
* Connect to Pinecone  
* Test local vs global retrieval  
* Inspect chunk quality  
* Validate RAG answers  

---

### 📘 03b_query_testing.ipynb  
* Quick manual testing  
* Multilingual queries  
* Edge-case behavior  
* RAG vs fallback  

---

### 📘 04_model_evaluation.ipynb  
* Evaluate RAG performance  
* Detect context strength  
* Generate evaluation plots  
* Compare fallback vs RAG  
* Save results to evaluation JSON  

---

# 🛠 Backend Components

---

## ⚙️ `config.py`
Manages all project directories and ensures they exist (raw, processed, results).  
Helps avoid FileNotFound errors.  
*(auto-created folders: RAW_DIR, PROCESSED_DIR, RESULTS_DIR)*  

---

## 🎥 `data_loader.py` — Transcript Downloader
* Downloads YouTube transcripts  
* If missing → Whisper speech-to-text  
* Saves transcript into `data/raw`  

---

## ✂️ `text_preprocessing.py` — Cleaning + Chunking  
* Cleans timestamps, noise, filler words  
* Splits into clean overlapping chunks  
* Saves chunks to `data/processed/<video_id>_chunks.txt`  

---

## 🧩 `embeddings_utils.py` — Embeddings → Pinecone  
Uploads embeddings into:
* `all_videos` (global RAG)  
* `<video_id>` (local RAG)  

Each chunk becomes a vector in Pinecone.  

---

## 🔍 `rag_pipeline.py` — Retrieval Pipeline  
* Connects to Pinecone  
* Builds retrievers  
* Builds RetrievalQA chains  
* Used in notebooks + evaluation  

---

# 🤖 Medibot Agents Overview

---

## 🟦 `medibot_agent.py` — RAG Agent (Notebook Use)

This is the **original hybrid RAG agent**, used in:

- RAG testing  
- Evaluation notebooks  
- Pinecone experiments  

### Purpose:
* Focused on retrieval logic  
* Hybrid RAG + fallback  
* Ideal for debugging and understanding the pipeline  

### Why separate?
This agent is lightweight and great for backend evaluation — but not specialized enough for the Streamlit UI.

---

## 🟩 `medibot_agent_v2.py` — Streamlit App Agent (Full Version)

This version powers the **actual app**.  
It was built **from scratch** for simplicity and reliability in the UI.

### Features:
* Full per-user medical memory  
* Context-strength detection  
* Strict medical filtering  
* Video-mode override (local RAG)  
* Automatic language detection  
* HTML formatting  
* Extra medical info section (recommendations, prevention, fun fact)  

### Why separate?
Keeping the app logic separate avoids complexity and ensures smooth UI behavior.

---

# 🖥 Streamlit App (`app.py`)

Controls:

* UI layout + styling  
* Memory management  
* Video upload  
* Transcript → chunking → embedding  
* Local/global RAG logic  
* Answer formatting  
* Extra medical info section  

---

# 📦 Installation & Setup

## 1️⃣ Clone the repository
```bash
git clone <your-repo-url>
cd FINAL_PROJECT_AI_YOUTUBE_QA
```

---

## 2️⃣ Create your `.env`
```
OPENAI_API_KEY=your_key
PINECONE_API_KEY=your_key
```

---

## 3️⃣ Install dependencies

### Option A — pip
```bash
pip install -r requirements.txt
```

### Option B — conda
```bash
conda env create -f environment.yaml
conda activate medibot_env
```

---

## 4️⃣ Run the Streamlit App
```bash
streamlit run app/app.py
```

---

# 📘 How to Use Medibot

### 🔹 A. Ask a medical question  
Works immediately — no video required.

---

### 🔹 B. Upload a YouTube lecture  
Medibot will:  
✓ download transcript  
✓ transcribe with Whisper if needed  
✓ clean + chunk  
✓ embed  
✓ push to Pinecone  

---

### 🔹 C. Use Local RAG  
Selecting a video activates **strict local retrieval** from that video only.

---

### 🔹 D. Use Medical Memory  
View/reset your medical memory from the sidebar.

---

# 🧪 Evaluation Files

### **qa_eval.json**  
Used to evaluate RAG vs fallback answers.

### **video_index.json**  
Stores every uploaded video with:  
* title  
* url  
* timestamps  
* metadata  

---

# 📜 Requirements (Full)

```
streamlit
python-dotenv
openai
langchain
langchain-openai
langchain-community
langchain-core
langchain-text-splitters
pinecone-client
pinecone
tiktoken
faster-whisper
yt-dlp
sentence-transformers
numpy
pydantic
requests
```

---

# 🧪 Conda Environment (Optional)

```yaml
name: medibot_env
channels:
  - conda-forge
  - defaults
dependencies:
  - python=3.10
  - pip
  - pip:
      - streamlit
      - python-dotenv
      - openai
      - langchain
      - langchain-openai
      - langchain-community
      - langchain-core
      - langchain-text-splitters
      - pinecone-client
      - pinecone
      - tiktoken
      - faster-whisper
      - yt-dlp
      - sentence-transformers
      - numpy
      - pydantic
      - requests
```

---

# 🎖️ Credits

Built by **Patrik-Jordy-Johhan Bobcsok**  
Ironhack Berlin — Final Project  

**Powered by GPT-4o · Pinecone · Whisper · LangChain · Streamlit**

---
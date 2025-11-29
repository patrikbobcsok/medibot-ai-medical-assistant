import os
from dotenv import load_dotenv
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Pinecone as PineconeVectorStore
from pinecone import Pinecone

# Loading environment variables (API keys, secrets, etc.)
load_dotenv()

# 🔗 Connecting to Pinecone
def connect_pinecone(index_name: str):
    """
    Connecting to an existing Pinecone index and returning a LangChain-ready vector store.
    """

    # Checking for Pinecone API key before proceeding.
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise ValueError("❌ Missing Pinecone API key")

    # Initializing Pinecone client.
    pc = Pinecone(api_key=api_key)

    # Verifying that the requested index exists.
    existing = [idx["name"] for idx in pc.list_indexes()]
    if index_name not in existing:
        raise ValueError(f"❌ Index '{index_name}' does not exist.")

    # Initializing the embedding model for consistent retrieval.
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    print(f"🔗 Connected to Pinecone index: {index_name}")

    # Returning a vector store for later retrieval functions.
    return PineconeVectorStore.from_existing_index(
        index_name=index_name,
        embedding=embeddings
    )


# 🧠 Building the RAG pipeline
def build_rag_pipeline(index_name="medibot-youtube", namespace="all_videos"):
    """
    Building a complete RetrievalQA pipeline using a Pinecone vector store and an OpenAI LLM.
    Returning a LangChain chain that answers questions via RAG.
    """

    # Creating a vector store connection based on the existing Pinecone index.
    vector_store = connect_pinecone(index_name)

    # Creating a retriever configured to search within a specific namespace.
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 5, "namespace": namespace}
    )

    # Initializing the language model responsible for generating answers.
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    # Combining retriever + LLM into a RetrievalQA chain.
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff"
    )

    print(f"🧠 RAG ready — namespace={namespace}")
    return qa

# 🔍 Getting a retriever
def get_retriever(index_name="medibot-youtube", namespace="all_videos"):
    """
    Returning a retriever object for manual context inspection,
    evaluation workflows, or custom retrieval operations.
    """
    vector_store = connect_pinecone(index_name)
    return vector_store.as_retriever(
        search_kwargs={"k": 5, "namespace": namespace}
    )

# ❓ Quick one-shot RAG query
def answer_query(question: str, index_name="medibot-youtube", namespace="all_videos"):
    """
    Quickly building a RAG pipeline and running a single question through it.
    Used mainly for testing or notebook experimentation.
    """

    # Building the RAG pipeline (retriever + LLM).
    qa = build_rag_pipeline(index_name=index_name, namespace=namespace)

    # Running the query and capturing the answer.
    answer = qa.run(question)

    # Printing the final result for immediate inspection.
    print(f"❓ Question: {question}\n💬 Answer: {answer}")

    return answer
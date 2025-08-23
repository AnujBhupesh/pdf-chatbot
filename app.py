import os
import streamlit as st
from dotenv import load_dotenv
from rag_engine import RAGEngine  # Your class that handles PDF ingest + Q&A
from langchain_community.llms import Ollama

# ---- Env ----
load_dotenv()

# ---- Streamlit Page Config ----
st.set_page_config(page_title="PDF Chatbot + 2-Page Summary", layout="wide")
st.title("📄➡️🤖 PDF Chatbot + 2-Page Summary")
st.caption("Upload a PDF, ask questions with citations, and generate a ~2-page summary.")

# ---- Sidebar Settings ----
with st.sidebar:
    st.header("Settings")
    provider = st.selectbox("Model Provider", ["ollama"], index=0)
    st.write("🖥️ Using Ollama locally")
    # If you prefer a different local model, change here (e.g., 'llama3:8b' or 'phi3:mini')
    ollama_model = st.text_input("Ollama model tag", value="llama3")

# ---- Initialize LLM once (global for this script run) ----
llm = None
if provider == "ollama":
    # Make sure `ollama run llama3` works on your machine and Ollama is running
    llm = Ollama(model=ollama_model)

# ---- File Uploader ----
uploaded_file = st.file_uploader("Upload your PDF here", type=["pdf"])

if uploaded_file:
    # Ensure data folder exists
    os.makedirs("data", exist_ok=True)
    pdf_path = os.path.join("data", uploaded_file.name)

    # Save uploaded PDF
    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.success(f"✅ Uploaded {uploaded_file.name} successfully!")

    # Initialize RAG Engine
    rag = RAGEngine(model_provider=provider)

    # Process PDF
    with st.spinner("Processing PDF... This may take a few minutes for large files."):
        rag.process_pdf(pdf_path)
    st.success("📚 PDF processed and ready for Q&A!")

    # ---- Q&A Section ----
    user_question = st.text_input("Ask a question about the PDF:")

    if user_question:
        context_answer = rag.ask_question(user_question)

        # Use Ollama LLM (LangChain .invoke returns a string for LLMs)
        prompt = (
            "Answer the following question using only the context below. "
            "If the context is insufficient, say you don't have enough information.\n\n"
            f"Context:\n{context_answer}\n\n"
            f"Question: {user_question}"
        )
        final_answer = llm.invoke(prompt)

        st.markdown("**Answer:**")
        st.write(final_answer)

    # ---- 2-Page Summary ----
    if st.button("Generate 2-Page Summary"):
        with st.spinner("Generating summary..."):
            # Pull a broad slice of pages/chunks
            docs = rag.vectorstore.similarity_search("summarize the entire document", k=50)
            context = " ".join(d.page_content for d in docs)

            summary_prompt = (
                "Summarize the following document into about 1000–1500 words (~2 pages). "
                "Keep it structured with clear section headings and concise paragraphs. "
                "Avoid hallucinating details not present in the text.\n\n"
                f"{context}"
            )
            summary = llm.invoke(summary_prompt)

        st.subheader("📄 2-Page Summary")
        st.write(summary)

# ---- Watermark (once) ----
st.markdown(
    """
    <style>
    body::after {
        content: "Project By Anuj Chaudhari";
        color: rgba(255, 255, 255, 0.3);
        font-size: 40px;
        position: fixed;
        bottom: 10px;
        right: 10px;
        pointer-events: none;
        z-index: 9999;
    }
    </style>
    """,
    unsafe_allow_html=True
)

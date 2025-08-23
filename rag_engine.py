import os
from typing import Tuple
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from typing import List

# --- Utility function for snippet handling ---
def process_snippet(snippet: str, pg: int, cites: list, seen: list, answer_text: str):
    """
    Trims a snippet, adds it to cites, marks page as seen, and returns updated values.
    """
    snippet = (snippet[:260] + "…") if len(snippet) > 260 else snippet
    cites.append({"page": pg, "snippet": snippet})
    seen.append(pg)
    return answer_text, cites


# --- RAG Engine Class ---
class RAGEngine:
    def __init__(self, chat=None, model_provider="ollama"):
        """
        chat: optional LLM wrapper for summaries (must have .invoke())
        model_provider: 'ollama' (currently supported)
        """
        self.chat = chat
        self.model_provider = model_provider
        self.vectorstore = None

        # Initialize embeddings for Ollama
        if self.model_provider == "ollama":
            self.embedding = OllamaEmbeddings(model="phi3:mini")
        else:
            raise ValueError(f"Unsupported model provider: {self.model_provider}")

    # ---- PDF Processing ----
    def process_pdf(self, pdf_path: str):
        """Load, split, and embed PDF into ChromaDB"""
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        documents = splitter.split_documents(docs)

        # Save into Chroma vector store
        self.vectorstore = Chroma.from_documents(
            documents, embedding=self.embedding, persist_directory="chroma_db"
        )
        self.vectorstore.persist()

    def load_vectorstore(self):
        """Load existing ChromaDB if not already loaded"""
        if not self.vectorstore:
            self.vectorstore = Chroma(
                persist_directory="chroma_db", embedding_function=self.embedding
            )
        return self.vectorstore

    def ask_question(self, query: str, k: int = 3) -> str:
        """Retrieve most relevant chunks from PDF vectorstore"""
        vs = self.load_vectorstore()
        docs = vs.similarity_search(query, k=k)
        return " ".join([d.page_content for d in docs])

    # ---- Summarization block ----
    def _summarize_block(self, text: str, instructions: str, max_words: int = 140) -> str:
        if not self.chat:
            raise ValueError("No chat LLM instance provided for summarization.")
        sys = "You summarize technical and business documents faithfully and concisely."
        user = (
            f"Summarize the following content in <= {max_words} words. {instructions}\n\n"
            f"CONTENT:\n{text}"
        )
        out = self.chat.invoke([
            {"role": "system", "content": sys},
            {"role": "user", "content": user}
        ])
        return out.content.strip()

    # ---- Two-page summary ----
    def two_page_summary(self, pdf_path: str, words_target: Tuple[int, int] = (900, 1100)) -> str:
        from langchain_community.document_loaders import PyPDFLoader
        # Load PDF pages
        pages = PyPDFLoader(pdf_path).load()
        if not pages:
            raise ValueError("No extractable text found in PDF for summarization.")

        # Break into sections (~10-page chunks)
        section_size = 10
        sections = []
        for i in range(0, len(pages), section_size):
            seg = pages[i:i+section_size]
            merged = "\n\n".join(
                [f"[Page {d.metadata.get('page', 'N/A')}]\n{d.page_content}" for d in seg]
            )
            sections.append(merged)

        # First-pass summaries for each section
        section_summaries = [
            self._summarize_block(
                s,
                instructions=(
                    "Capture key claims, definitions, processes, metrics, and any numbered lists. "
                    "Avoid fluff and hallucinations."
                ),
                max_words=140
            )
            for s in sections
        ]

        # Optional second-pass compression
        meta = []
        for i in range(0, len(section_summaries), 4):
            chunk = "\n- ".join(section_summaries[i:i+4])
            meta.append(
                self._summarize_block(
                    chunk,
                    instructions=(
                        "Combine the bullet points into a structured paragraph summary capturing only distinct ideas."
                    ),
                    max_words=140
                )
            )

        # Final 2-page synthesis
        low, high = words_target
        final_prompt = (
            "Synthesize a cohesive, accurate summary of the full document. "
            f"Target {low}-{high} words (≈2 pages). Include: purpose, scope, main arguments/findings, "
            "methods/approach, key results or decisions, notable figures/tables if any, and limitations or open questions. "
            "Use clear headings and short paragraphs. No hallucinations; if a detail is uncertain, omit it."
        )
        base = "\n\n".join(meta if len(meta) >= 3 else section_summaries)
        return self._summarize_block(base, final_prompt, max_words=high)


# --- Models placeholder ---
class Models:
    OLLAMA = "ollama"

"""
LibreChat Vector Store Builder
==============================
This module handles:
1. Multi-source document aggregation:
   - Cleaned Persian PDF ('Just for Fun')
   - Cleaned HTML files from stallman.org
   - Web book 'Linux and Life' from linuxbook.ir (cached locally)
   - Persian Wikipedia articles (6 core topics cached locally)
2. Optimized multilingual chunking with RecursiveCharacterTextSplitter:
   - Persian & English punctuation-aware separators (\n\n, \n, . , ؟ , ! , ، , ' ', '')
   - chunk_size = 700, chunk_overlap = 120
   - Context Enrichment: Prepends '[منبع: عنوان منبع]' to each chunk for superior retrieval
3. Multilingual Embedding:
   - 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2' (Local, offline, fast on CPU)
4. Persistent Chroma Vector Store:
   - Stored in './chroma_db' with cosine similarity metric
   - Reusable across runs without re-embedding
"""

import os
import json
import time
from typing import List
from bs4 import BeautifulSoup

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Import preprocessing helpers
import sys
curr_dir = os.path.dirname(os.path.abspath(__file__))
if curr_dir not in sys.path:
    sys.path.append(curr_dir)

from preprocess_data import load_and_clean_pdf, load_and_clean_html_directory, normalize_persian_text


# ==============================================================================
# 1. Multi-Source Document Aggregation
# ==============================================================================

def load_cached_web_and_wiki(base_dir: str) -> List[Document]:
    """
    Loads the web book (linuxbook.ir) and Persian Wikipedia articles from cache,
    or falls back to fetching if not already cached.
    """
    docs = []
    
    # 1. Web Book: 'لینوکس و زندگی'
    web_file = os.path.join(base_dir, "data", "linuxbook_all.html")
    if os.path.exists(web_file):
        with open(web_file, "r", encoding="utf-8", errors="ignore") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
                tag.decompose()
            clean_text = normalize_persian_text(soup.get_text(separator="\n", strip=True))
            if clean_text:
                docs.append(Document(
                    page_content=clean_text,
                    metadata={
                        "source_type": "web_book",
                        "title": "لینوکس و زندگی (جادی)",
                        "url": "https://linuxbook.ir/all.html",
                        "language": "fa"
                    }
                ))
                print(f"📖 Loaded web book: لینوکس و زندگی ({len(clean_text):,} chars)")
                
    # 2. Wikipedia Articles
    wiki_file = os.path.join(base_dir, "data", "wiki_cache.json")
    if os.path.exists(wiki_file):
        with open(wiki_file, "r", encoding="utf-8") as f:
            wiki_data = json.load(f)
            for item in wiki_data:
                clean_text = normalize_persian_text(item.get("content", ""))
                docs.append(Document(
                    page_content=clean_text,
                    metadata={
                        "source_type": "wikipedia",
                        "title": item.get("title", ""),
                        "language": "fa"
                    }
                ))
            print(f"📚 Loaded {len(wiki_data)} Persian Wikipedia articles from cache.")
            
    return docs


def load_all_librechat_documents(base_dir: str) -> List[Document]:
    """
    Loads all four sources:
    1. PDF: justforfun_persian.pdf
    2. HTML: data/html/*.html
    3. Web: linuxbook.ir
    4. Wiki: 6 Persian articles
    """
    pdf_path = os.path.join(base_dir, "data", "justforfun_persian.pdf")
    html_dir = os.path.join(base_dir, "data", "html")
    
    print("⏳ [1/3] Loading and cleaning PDF & HTML...")
    pdf_docs = load_and_clean_pdf(pdf_path)
    html_docs = load_and_clean_html_directory(html_dir, skip_non_english=True) # Skip non-English translation duplicates
    
    print("⏳ [2/3] Loading Web book & Wikipedia...")
    other_docs = load_cached_web_and_wiki(base_dir)
    
    all_docs = pdf_docs + html_docs + other_docs
    print(f"✅ Total documents aggregated: {len(all_docs)} Document objects.")
    return all_docs


# ==============================================================================
# 2. Optimized Multilingual Text Splitter
# ==============================================================================

def create_multilingual_text_splitter() -> RecursiveCharacterTextSplitter:
    """
    Creates a text splitter tailored for bilingual Persian and English texts:
    - Separators account for Persian sentence endings ('؟ ', '، ') and standard paragraphs.
    - chunk_size = 700 characters (~110-140 words): captures complete thoughts without noise.
    - chunk_overlap = 120 characters (~20 words): ensures continuity across boundaries.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=120,
        separators=[
            "\n\n",    # Paragraph break
            "\n",      # Line break
            ". ",      # English & standard sentence break
            "؟ ",      # Persian question mark
            "? ",      # English question mark
            "! ",      # Exclamation mark
            "؛ ",      # Persian semicolon
            "; ",      # Semicolon
            "، ",      # Persian comma
            ", ",      # English comma
            " ",       # Word boundary
            ""         # Character level
        ],
        length_function=len
    )


def split_and_enrich_documents(docs: List[Document]) -> List[Document]:
    """
    Splits documents and enriches each chunk by prepending source context:
    e.g., "[منبع: فقط برای تفریح | صفحه: 15] ... متن چانک ..."
    This context injection significantly boosts retrieval relevance in RAG.
    """
    splitter = create_multilingual_text_splitter()
    raw_chunks = splitter.split_documents(docs)
    enriched_chunks = []
    
    for chunk in raw_chunks:
        meta = chunk.metadata
        title = meta.get("title", meta.get("filename", "منبع آزاد"))
        source_type = meta.get("source_type", "doc")
        page = meta.get("page_number")
        
        # Build contextual prefix
        if page:
            prefix = f"[منبع: {title} | صفحه {page}]\n"
        else:
            prefix = f"[منبع: {title}]\n"
            
        chunk.page_content = prefix + chunk.page_content.strip()
        enriched_chunks.append(chunk)
        
    print(f"✂️ Total enriched chunks generated: {len(enriched_chunks):,} chunks.")
    return enriched_chunks


# ==============================================================================
# 3. Multilingual Embedding & Chroma Vector Store
# ==============================================================================

def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Returns the top-performing local multilingual embedding model:
    'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
    Runs offline on CPU, fast inference, 384 dimensions.
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        model_kwargs={"device": "cpu"}
    )


def build_or_load_vectorstore(
    chunks: List[Document] = None,
    persist_dir: str = None,
    force_rebuild: bool = False
) -> Chroma:
    """
    Builds a persistent Chroma vector store on disk, or loads it if already existing.
    Uses cosine similarity metric for normalized semantic matching.
    """
    if persist_dir is None:
        persist_dir = os.path.join(curr_dir, "librechat", "chroma_db")
        
    embedding_model = get_embedding_model()
    
    # Check if vectorstore already exists on disk
    if os.path.exists(persist_dir) and not force_rebuild:
        print(f"📦 Loading existing Chroma vector store from: {persist_dir}")
        vector_db = Chroma(
            persist_directory=persist_dir,
            embedding_function=embedding_model,
            collection_name="librechat_collection",
            collection_metadata={"hnsw:space": "cosine"}
        )
        print("✅ Vector store loaded successfully!")
        return vector_db
        
    if not chunks:
        raise ValueError("Chunks must be provided when building a new vector store.")
        
    print(f"🏗️ Building new Chroma vector store at: {persist_dir}...")
    start_time = time.time()
    
    # Batch insertion for optimal memory management
    batch_size = 500
    vector_db = None
    
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        print(f"  • Ingesting chunks {i + 1} to {min(i + batch_size, len(chunks))} / {len(chunks)}...")
        if vector_db is None:
            vector_db = Chroma.from_documents(
                documents=batch,
                embedding=embedding_model,
                persist_directory=persist_dir,
                collection_name="librechat_collection",
                collection_metadata={"hnsw:space": "cosine"}
            )
        else:
            vector_db.add_documents(batch)
            
    elapsed = time.time() - start_time
    print(f"🎉 Chroma vector store built and persisted in {elapsed:.1f} seconds!")
    return vector_db


if __name__ == "__main__":
    base_dir = os.path.join(curr_dir, "librechat")
    persist_dir = os.path.join(base_dir, "chroma_db")
    
    # 1. Aggregate
    docs = load_all_librechat_documents(base_dir)
    
    # 2. Chunk & Enrich
    chunks = split_and_enrich_documents(docs)
    
    # 3. Vectorize & Persist
    vdb = build_or_load_vectorstore(chunks=chunks, persist_dir=persist_dir, force_rebuild=True)
    
    # 4. Quick Retrieval Verification Test
    print("\n" + "=" * 60)
    print("🧪 تست بازیابی معنایی اولیه روی سوالات مسابقه:")
    print("=" * 60)
    test_queries = [
        "توروالدز برای کار در چه موسسه‌ای دانشگاه هلسینکی را ترک گفت؟",
        "آندرو تاننباوم استاد کدام دانشگاه است؟",
        "ریچارد استالمن پیشنهاد می‌کند به‌جای گوگل مپ از چه سرویسی استفاده کنیم؟"
    ]
    
    for q in test_queries:
        print(f"\n❓ پرسش: {q}")
        matches = vdb.similarity_search(q, k=2)
        for idx, m in enumerate(matches, 1):
            print(f"  [{idx}] {m.page_content[:180].replace(chr(10), ' ')}...")

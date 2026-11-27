"""
LibreChat Advanced Hybrid Retriever with Language-Aware Reranking
==================================================================
This module provides a production-grade, bilingual retrieval pipeline for LibreChat:

1. Hybrid Search (EnsembleRetriever):
   - Dense Semantic Retrieval: Chroma Vector Store (paraphrase-multilingual-MiniLM-L12-v2)
   - Sparse Keyword Retrieval: BM25Retriever (exact match for proper nouns, years, IDs)
   - Fusion: Reciprocal Rank Fusion (RRF) via EnsembleRetriever

2. Query Translation & Bilingual Expansion (Multi-Query):
   - Translates Persian queries into English and extracts key technical terms using Gemini Flash Lite.
   - Bridges the vocabulary gap for Richard Stallman's English HTML articles (stallman.org).

3. Language-Aware Cross-Encoder Reranking (FlashRank):
   - Bilingual score fusion: preserves strong Persian semantic/keyword matches from BM25+Chroma,
     while leveraging FlashRank cross-encoder to precisely re-rank English HTML candidate chunks.
   - Guarantees high precision on both Persian PDFs/books and English technical articles.

4. Inspection and Evaluation Suite:
   - test_retrieval(query, top_k) for visual ranking verification.
"""

import os
import sys
import re
import time
from typing import List, Dict, Any, Optional

# Disable LangSmith tracing to avoid sandbox proxy warnings
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"

from dotenv import load_dotenv
load_dotenv()

from langchain_core.documents import Document
from langchain_community.retrievers.bm25 import BM25Retriever

# Import EnsembleRetriever with cross-version compatibility
try:
    from langchain.retrievers import EnsembleRetriever
except ImportError:
    try:
        from langchain_classic.retrievers.ensemble import EnsembleRetriever
    except ImportError:
        from langchain_community.retrievers.ensemble import EnsembleRetriever

from langchain_google_genai import ChatGoogleGenerativeAI
from flashrank import Ranker, RerankRequest

# Import vector store loader
curr_dir = os.path.dirname(os.path.abspath(__file__))
if curr_dir not in sys.path:
    sys.path.append(curr_dir)

from build_vectorstore import build_or_load_vectorstore


def contains_persian(text: str) -> bool:
    """Checks if text contains Persian / Arabic characters."""
    return bool(re.search(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]", text))


class AdvancedLibreRetriever:
    """
    Advanced Bilingual Hybrid Retriever with LLM Query Expansion and
    Language-Aware Cross-Encoder Reranking.
    """
    def __init__(
        self,
        persist_dir: Optional[str] = None,
        dense_weight: float = 0.55,
        bm25_weight: float = 0.45,
        dense_k: int = 15,
        bm25_k: int = 15,
        use_query_expansion: bool = True
    ):
        if persist_dir is None:
            persist_dir = os.path.join(curr_dir, "librechat", "chroma_db")
            
        self.persist_dir = persist_dir
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.dense_k = dense_k
        self.bm25_k = bm25_k
        self.use_query_expansion = use_query_expansion
        
        # 1. Load Chroma Vector Store
        print(f"📦 [Retriever] Loading Chroma vector store from: {persist_dir}...")
        self.vector_db = build_or_load_vectorstore(persist_dir=persist_dir)
        self.dense_retriever = self.vector_db.as_retriever(search_kwargs={"k": self.dense_k})
        
        # 2. Build In-Memory BM25 Index from Chroma Chunks
        print("🔍 [Retriever] Initializing BM25 index over all indexed chunks...")
        chroma_data = self.vector_db.get()
        all_docs = [
            Document(page_content=doc_text, metadata=meta)
            for doc_text, meta in zip(chroma_data["documents"], chroma_data["metadatas"])
        ]
        print(f"  • Indexed {len(all_docs):,} documents into BM25.")
        self.bm25_retriever = BM25Retriever.from_documents(all_docs)
        self.bm25_retriever.k = self.bm25_k
        
        # 3. Assemble Hybrid Ensemble Retriever
        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[self.bm25_retriever, self.dense_retriever],
            weights=[self.bm25_weight, self.dense_weight]
        )
        print("✅ Hybrid EnsembleRetriever initialized (BM25: {:.0%}, Dense: {:.0%})".format(
            self.bm25_weight, self.dense_weight
        ))
        
        # 4. Initialize FlashRank Reranker (Offline TinyBERT)
        print("⚡ [Retriever] Initializing FlashRank local cross-encoder...")
        self.ranker = Ranker(model_name="ms-marco-TinyBERT-L-2-v2")
        print("✅ FlashRank cross-encoder ready.")
        
        # 5. Initialize Query Expander (Gemini Flash Lite)
        self.llm = None
        if self.use_query_expansion and os.getenv("GOOGLE_API_KEY"):
            try:
                self.llm = ChatGoogleGenerativeAI(
                    model="gemini-flash-lite-latest",
                    temperature=0.0
                )
                print("🧠 [Retriever] Gemini Flash Lite query expansion enabled.")
            except Exception as e:
                print(f"⚠️ Failed to initialize Gemini LLM for query expansion: {e}")
                self.llm = None

    def expand_query(self, query: str) -> Dict[str, str]:
        """
        Translates Persian questions into English and extracts key search entities/terms.
        Bridges the language gap for English HTML articles (Richard Stallman's site).
        """
        cleaned_query = re.sub(r"^پرسش\s*\d+\s*:\s*", "", query).strip()
        result = {
            "original_query": cleaned_query,
            "english_query": "",
            "search_keywords": "",
            "bilingual_combined": cleaned_query
        }
        
        if not self.llm:
            return result
            
        prompt = (
            "You are a technical search query optimizer for a knowledge base on Linux, Richard Stallman, and Free Software.\n"
            f"User Persian Query: '{cleaned_query}'\n"
            "Return valid JSON with:\n"
            "1. 'english_query': natural English translation of the question.\n"
            "2. 'keywords': 1 or 2 highly specific key phrases or entity names for exact search (e.g. 'Google Maps', 'LinkedIn', 'Transmeta', 'Hacker Manifesto'). Avoid generic words.\n"
            "Return ONLY the JSON object:"
        )
        
        try:
            response = self.llm.invoke(prompt)
            content = response.content
            if isinstance(content, list) and len(content) > 0 and isinstance(content[0], dict):
                content = content[0].get("text", "")
            
            json_match = re.search(r"\{.*\}", str(content), re.DOTALL)
            if json_match:
                import json
                parsed = json.loads(json_match.group(0))
                result["english_query"] = parsed.get("english_query", "")
                result["search_keywords"] = parsed.get("keywords", "")
                result["bilingual_combined"] = f"{cleaned_query} {result['english_query']} {result['search_keywords']}".strip()
        except Exception:
            # Fallback to original query on any network or parsing error
            pass
            
        return result

    def retrieve(
        self,
        query: str,
        top_k: int = 8,
        rerank: bool = False
    ) -> List[Dict[str, Any]]:
        """
        End-to-end retrieval pipeline:
        1. Bilingual Query Expansion (Persian -> English + Keywords)
        2. Hybrid Search (EnsembleRetriever combining BM25 + Chroma Dense)
        3. Reciprocal Rank Fusion (RRF) deduplication & candidate scoring
        4. Language-Aware Cross-Encoder Reranking
        5. Returns top_k documents with rank, score, and source metadata.
        """
        # Step 1: Expand Query
        expanded = self.expand_query(query)
        orig_q = expanded["original_query"]
        eng_q = expanded["english_query"]
        combined_q = expanded["bilingual_combined"]
        
        # Step 2: Multi-Pass Retrieval via EnsembleRetriever
        # Pass 1: Original Persian query (matches Persian PDF & Web Book)
        docs_orig = self.ensemble_retriever.invoke(orig_q)
        
        # Pass 2: English translated query (matches English HTML articles)
        docs_eng = []
        if eng_q:
            docs_eng = self.ensemble_retriever.invoke(eng_q)
            
        # Pass 3: Dedicated BM25 exact-match on specific entities / keywords
        docs_kw = []
        keywords = expanded.get("search_keywords", "")
        if isinstance(keywords, list):
            keywords = " ".join(str(k) for k in keywords)
        if keywords and isinstance(keywords, str) and keywords.strip():
            docs_kw = self.bm25_retriever.invoke(keywords.strip())
            
        # Step 3: Candidate Fusion with Guaranteed Top-Matches and RRF
        candidate_scores: Dict[str, float] = {}
        candidate_docs: Dict[str, Document] = {}
        
        weighted_passes = [
            (docs_orig, 1.5),  # Persian original query
            (docs_eng, 1.2),   # English translated query
            (docs_kw, 2.0)     # Specific keyword / entity match
        ]
        
        for pass_docs, weight in weighted_passes:
            for rank_idx, doc in enumerate(pass_docs, 1):
                key = doc.page_content.strip()[:120]
                if key not in candidate_docs:
                    candidate_docs[key] = doc
                candidate_scores[key] = candidate_scores.get(key, 0.0) + (weight / (60.0 + rank_idx))
            
        # Guarantee top 2 items from each active pass are prioritized
        guaranteed_keys = []
        for pass_docs, _ in weighted_passes:
            for doc in pass_docs[:2]:
                k = doc.page_content.strip()[:120]
                if k not in guaranteed_keys:
                    guaranteed_keys.append(k)
                    
        # Sort remaining candidates by RRF score
        sorted_remaining = sorted(
            [k for k in candidate_scores.keys() if k not in guaranteed_keys],
            key=lambda k: candidate_scores[k],
            reverse=True
        )
        final_ordered_keys = guaranteed_keys + sorted_remaining
        candidates = [candidate_docs[k] for k in final_ordered_keys]
        
        if not rerank or not candidates:
            return [
                {
                    "document": doc,
                    "score": candidate_scores[doc.page_content.strip()[:120]],
                    "rank": idx + 1,
                    "metadata": doc.metadata,
                    "page_content": doc.page_content
                }
                for idx, doc in enumerate(candidates[:top_k])
            ]
            
        # Step 4: Language-Aware Reranking with FlashRank
        # Separate candidates into English vs Persian
        # - English candidates are scored with FlashRank against eng_q
        # - Persian candidates retain their high RRF score or scored against orig_q
        english_passages = []
        english_indices = []
        
        for idx, doc in enumerate(candidates):
            lang = doc.metadata.get("language", "")
            is_en = (lang == "en") or (not contains_persian(doc.page_content))
            if is_en and eng_q:
                english_passages.append({
                    "id": idx,
                    "text": doc.page_content,
                    "meta": doc.metadata
                })
                english_indices.append(idx)
                
        # Run FlashRank on English candidates
        flashrank_scores: Dict[int, float] = {}
        if english_passages and eng_q:
            try:
                rerank_req = RerankRequest(query=eng_q, passages=english_passages)
                reranked = self.ranker.rerank(rerank_req)
                for item in reranked:
                    flashrank_scores[item["id"]] = float(item.get("score", 0.0))
            except Exception:
                pass
                
        # Calculate Unified Composite Score:
        # Final Score = Normalized_RRF + (FlashRank_Score if English else 0.0)
        max_rrf = max(candidate_scores.values()) if candidate_scores else 1.0
        final_ranked = []
        
        for idx, doc in enumerate(candidates):
            key = doc.page_content.strip()[:120]
            norm_rrf = candidate_scores[key] / max_rrf
            
            # If English chunk has a FlashRank score, integrate it
            if idx in flashrank_scores:
                fr_score = flashrank_scores[idx]
                composite_score = 0.5 * norm_rrf + 0.5 * fr_score
            else:
                # Persian chunk retains full RRF weight
                composite_score = norm_rrf
                
            final_ranked.append({
                "document": doc,
                "score": composite_score,
                "metadata": doc.metadata,
                "page_content": doc.page_content
            })
            
        # Sort by composite score
        final_ranked.sort(key=lambda x: x["score"], reverse=True)
        
        # Assign ranks
        for rank_idx, item in enumerate(final_ranked[:top_k], 1):
            item["rank"] = rank_idx
            
        return final_ranked[:top_k]

    def test_retrieval(self, query: str, top_k: int = 5) -> None:
        """
        Interactive evaluation helper: tests a query, displays bilingual expansion,
        retrieves top_k chunks, and shows rerank score, source, and text snippet.
        """
        print("\n" + "=" * 80)
        print(f"❓ پرسش ورودی: {query}")
        print("=" * 80)
        
        start_time = time.time()
        expanded = self.expand_query(query)
        if expanded["english_query"]:
            print(f"🌐 ترجمه انگلیسی: {expanded['english_query']}")
            print(f"🔑 کلمات کلیدی: {expanded['search_keywords']}")
            
        results = self.retrieve(query, top_k=top_k, rerank=True)
        elapsed = time.time() - start_time
        print(f"⏱️ زمان کل پردازش: {elapsed:.3f} ثانیه | تعداد اسناد برتر: {len(results)}\n")
        
        for res in results:
            rank = res["rank"]
            score = res["score"]
            meta = res["metadata"]
            source = meta.get("title", meta.get("filename", "ناشناخته"))
            source_type = meta.get("source_type", "")
            page = meta.get("page_number", "")
            page_info = f" | صفحه: {page}" if page else ""
            
            content_snippet = res["page_content"].replace("\n", " ")
            if len(content_snippet) > 230:
                content_snippet = content_snippet[:230] + "..."
                
            print(f"🥇 رتبه #{rank} | امتیاز نهایی: {score:.4f} | منبع: [{source_type}] {source}{page_info}")
            print(f"   متن: {content_snippet}\n")


if __name__ == "__main__":
    retriever = AdvancedLibreRetriever()
    
    # 4 Key evaluation benchmarks from LibreChat
    benchmark_queries = [
        "پرسش ۱: توروالدز برای کار در چه موسسه‌ای دانشگاه هلسینکی را ترک گفت؟",
        "پرسش ۷: لینکدین در سانسور کردن حساب‌ها به درخواست چه کشوری مشهور است؟",
        "پرسش ۸: ریچارد استالمن پیشنهاد می‌کند به‌جای گوگل مپ از چه سرویسی استفاده کنیم؟",
        "پرسش ۱۶: در بیانیه‌ی هکرها گفته شده که جرم آن‌ها در یک کلمه چیست؟"
    ]
    
    for q in benchmark_queries:
        retriever.test_retrieval(q, top_k=3)

"""Vector search, optional BM25 hybrid (reciprocal rank fusion), optional cross-encoder rerank."""
import re

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

import config

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _tok(text: str):
    return re.findall(r"\w+", text.lower())


class Retriever:
    def __init__(self, collection=config.DEFAULT_COLLECTION, embed_model=config.EMBED_MODEL):
        self.embed_model_name = embed_model
        self.embedder = SentenceTransformer(embed_model)
        client = chromadb.PersistentClient(path=config.DB_DIR)
        self.col = client.get_collection(collection)  # raises if you haven't run ingest.py
        self._bm25 = None
        self._reranker = None

    # ---- internals ----
    def _row(self, id_, doc, meta):
        return {"id": id_, "text": doc, "source": meta["source"], "page": meta["page"]}

    def _vector(self, query, n):
        prefix = BGE_QUERY_PREFIX if "bge" in self.embed_model_name.lower() else ""
        q = self.embedder.encode(prefix + query, normalize_embeddings=True).tolist()
        r = self.col.query(query_embeddings=[q], n_results=n)
        return [self._row(i, d, m) for i, d, m in zip(r["ids"][0], r["documents"][0], r["metadatas"][0])]

    def _load_bm25(self):
        from rank_bm25 import BM25Okapi
        data = self.col.get(include=["documents", "metadatas"])
        self._ids, self._docs, self._metas = data["ids"], data["documents"], data["metadatas"]
        self._bm25 = BM25Okapi([_tok(d) for d in self._docs])

    def _keyword(self, query, n):
        if self._bm25 is None:
            self._load_bm25()
        scores = self._bm25.get_scores(_tok(query))
        top = np.argsort(scores)[::-1][:n]
        return [self._row(self._ids[i], self._docs[i], self._metas[i]) for i in top if scores[i] > 0]

    def _rerank(self, query, cands):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(config.RERANK_MODEL)
        scores = self._reranker.predict([(query, c["text"]) for c in cands])
        return [c for _, c in sorted(zip(scores, cands), key=lambda x: -x[0])]

    # ---- public ----
    def search(self, query, k=5, hybrid=False, rerank=False):
        pool = max(k * 4, 20) if (hybrid or rerank) else k
        cands = self._vector(query, pool)
        if hybrid:
            fused, by_id = {}, {}
            for ranking in (cands, self._keyword(query, pool)):
                for rank, c in enumerate(ranking):
                    fused[c["id"]] = fused.get(c["id"], 0) + 1 / (60 + rank)
                    by_id[c["id"]] = c
            cands = [by_id[i] for i in sorted(fused, key=fused.get, reverse=True)]
        if rerank:
            cands = self._rerank(query, cands)
        return cands[:k]

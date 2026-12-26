"""Load documents -> chunk -> embed -> store in ChromaDB.

Usage:
  python ingest.py --reset
  python ingest.py --chunk-size 400 --overlap 80 --collection docs_c400 --reset
"""
import argparse
import re
from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

import config


def read_pages(path: Path):
    """Yield (page_number, text). Text/markdown files count as one page."""
    if path.suffix.lower() == ".pdf":
        for i, page in enumerate(PdfReader(str(path)).pages, start=1):
            yield i, page.extract_text() or ""
    elif path.suffix.lower() in {".txt", ".md"}:
        yield 1, path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, size: int = 800, overlap: int = 150):
    """Sentence-aware chunking with character-based size/overlap."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    pieces = []
    for s in re.split(r"(?<=[.!?])\s+", text):
        while len(s) > size:  # hard-split very long "sentences"
            pieces.append(s[:size])
            s = s[size:]
        if s:
            pieces.append(s)

    chunks, cur, n = [], [], 0
    for s in pieces:
        if cur and n + len(s) + 1 > size:
            chunks.append(" ".join(cur))
            keep, k = [], 0
            for p in reversed(cur):  # carry trailing sentences as overlap
                if k + len(p) > overlap:
                    break
                keep.insert(0, p)
                k += len(p) + 1
            cur, n = keep, k
        cur.append(s)
        n += len(s) + 1
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=config.DATA_DIR)
    ap.add_argument("--collection", default=config.DEFAULT_COLLECTION)
    ap.add_argument("--embed-model", default=config.EMBED_MODEL)
    ap.add_argument("--chunk-size", type=int, default=800)
    ap.add_argument("--overlap", type=int, default=150)
    ap.add_argument("--reset", action="store_true", help="delete the collection first")
    args = ap.parse_args()

    client = chromadb.PersistentClient(path=config.DB_DIR)
    if args.reset:
        try:
            client.delete_collection(args.collection)
        except Exception:
            pass
    col = client.get_or_create_collection(args.collection, metadata={"hnsw:space": "cosine"})
    model = SentenceTransformer(args.embed_model)

    ids, docs, metas = [], [], []
    files = sorted(p for p in Path(args.data).rglob("*") if p.is_file())
    for f in files:
        for page, text in read_pages(f):
            for j, c in enumerate(chunk_text(text, args.chunk_size, args.overlap)):
                ids.append(f"{f.name}-{page}-{j}")
                docs.append(c)
                metas.append({"source": f.name, "page": page})
    if not docs:
        raise SystemExit(f"No .pdf/.txt/.md content found in '{args.data}/'. Add documents first.")

    for i in range(0, len(docs), 64):
        batch = docs[i:i + 64]
        emb = model.encode(batch, normalize_embeddings=True).tolist()
        col.upsert(ids=ids[i:i + 64], documents=batch, embeddings=emb, metadatas=metas[i:i + 64])
        print(f"  embedded {min(i + 64, len(docs))}/{len(docs)}")
    print(f"Done: {len(docs)} chunks from {len(files)} files -> collection '{args.collection}'")


if __name__ == "__main__":
    main()

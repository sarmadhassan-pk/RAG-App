"""FAISS vector store and similarity search."""
import faiss


class Retriever:
    def __init__(self, chunks: list[dict], embedder):
        self.chunks = chunks
        self.embedder = embedder
        vectors = embedder.embed_documents([c["text"] for c in chunks])
        faiss.normalize_L2(vectors)  # inner product = cosine similarity
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query: str, k: int = 4) -> list[dict]:
        vector = self.embedder.embed_query(query)
        faiss.normalize_L2(vector)
        scores, ids = self.index.search(vector, min(k, len(self.chunks)))
        return [{**self.chunks[i], "score": float(s)}
                for s, i in zip(scores[0], ids[0])]

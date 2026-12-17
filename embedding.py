"""Open-source embeddings (BGE small) running locally on CPU."""
import numpy as np
from fastembed import TextEmbedding
from tokenizers import Tokenizer

MODEL_NAME = "BAAI/bge-small-en-v1.5"


class Embedder:
    def __init__(self):
        self.model = TextEmbedding(MODEL_NAME)
        self.tokenizer = Tokenizer.from_pretrained(MODEL_NAME)
        self.tokenizer.no_truncation()  # chunking needs every token

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self.model.passage_embed(texts)), dtype="float32")

    def embed_query(self, text: str) -> np.ndarray:
        return np.array(list(self.model.query_embed([text])), dtype="float32")

import json
import re
from pathlib import Path
from functools import lru_cache

import numpy as np
import requests


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CACHE_PATH = DATA_DIR / "embedding_cache.json"
OLLAMA_URL = "http://localhost:11434/api/embeddings"
EMBEDDING_MODEL = "nomic-embed-text:latest"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def cosine_similarity(query_vector, matrix):
    query = np.asarray(query_vector, dtype=np.float32)
    matrix = np.asarray(matrix, dtype=np.float32)

    query_norm = np.linalg.norm(query)
    matrix_norms = np.linalg.norm(matrix, axis=1)

    denominator = matrix_norms * query_norm
    denominator[denominator == 0] = 1e-12

    return np.dot(matrix, query) / denominator


class HybridRetriever:
    def __init__(self, chunks, cache_path=CACHE_PATH):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.cache_path = Path(cache_path)
        self.cache = load_json(self.cache_path) if self.cache_path.exists() else {}

        self.texts = [chunk["text"] for chunk in chunks]
        self.bm25 = BM25Okapi([tokenize(text) for text in self.texts])

        self.vectors = np.asarray(
            [self.get_embedding(text) for text in self.texts],
            dtype=np.float32
        )

    def get_embedding(self, text):
        if text not in self.cache:
            response = requests.post(
                OLLAMA_URL,
                json={"model": EMBEDDING_MODEL, "prompt": text},
                timeout=120
            )
            response.raise_for_status()
            self.cache[text] = response.json()["embedding"]
            self.cache_path.write_text(
                json.dumps(self.cache),
                encoding="utf-8"
            )

        return self.cache[text]

    def retrieve(self, question, candidate_count=50):
        query_vector = self.get_embedding(question)

        # BM25 ranking
        bm25_scores = self.bm25.get_scores(tokenize(question))
        bm25_order = np.argsort(bm25_scores)[::-1]

        # Dense vector ranking
        dense_scores = cosine_similarity(query_vector, self.vectors)
        dense_order = np.argsort(dense_scores)[::-1]

        # Weighted Reciprocal Rank Fusion
        rrf_scores = {}
        for rank, index in enumerate(bm25_order, start=1):
            rrf_scores[int(index)] = rrf_scores.get(int(index), 0) + 0.3 / (60 + rank)

        for rank, index in enumerate(dense_order, start=1):
            rrf_scores[int(index)] = rrf_scores.get(int(index), 0) + 0.7 / (60 + rank)

        ranked_indices = sorted(
            rrf_scores,
            key=rrf_scores.get,
            reverse=True
        )

        return [
            {
                **self.chunks[index],
                "hybrid_score": float(rrf_scores[index]),
                "hybrid_rank": rank
            }
            for rank, index in enumerate(
                ranked_indices[:candidate_count],
                start=1
            )
        ]


def find_rank(results, expected_chunk_id):
    for item in results:
        if item["chunk_id"] == expected_chunk_id:
            return item.get("hybrid_rank", item.get("rerank_rank"))
    return None

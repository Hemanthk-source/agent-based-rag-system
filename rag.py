"""Document loading, chunking and retrieval (local TF-IDF, no API needed)."""
import glob
import os
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    text: str
    source: str
    idx: int


def read_file(path: str) -> str:
    if path.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
    with open(path, encoding="utf-8", errors="ignore") as f:
        return f.read()


def chunk_text(text: str, size: int = 120, overlap: int = 30) -> list[str]:
    """Split text into overlapping chunks of ~`size` words."""
    words = text.split()
    step = max(size - overlap, 1)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step) if words[i:i + size]]


class Retriever:
    def __init__(self, data_dir: str = "data"):
        self.chunks: list[Chunk] = []
        for path in sorted(glob.glob(os.path.join(data_dir, "**", "*"), recursive=True)):
            if not path.lower().endswith((".txt", ".md", ".pdf")):
                continue
            name = os.path.basename(path)
            for i, piece in enumerate(chunk_text(read_file(path))):
                self.chunks.append(Chunk(piece, name, i))
        if not self.chunks:
            raise RuntimeError(f"No .txt/.md/.pdf documents found in '{data_dir}/'")
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(c.text for c in self.chunks)

    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        top = scores.argsort()[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in top if scores[i] > 0]

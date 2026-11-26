"""Local lexical search shared by Studio entry points."""

import math
import re
from collections import Counter

WORDS = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*")


def tokens(text):
    return WORDS.findall(text.casefold())


class DocumentSearch:
    """Lexical search within one PDF's chunks."""

    def __init__(self, rows, *, tokenize=tokens):
        self.rows = rows
        self.tokenize = tokenize
        self.counts = [Counter(tokenize(row["source_text"])) for row in rows]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.average = max(1, sum(self.lengths) / len(rows))
        self.frequency = Counter(word for count in self.counts for word in count)

    def hybrid(self, question, *, fusion="dbsf", minimum_matches=1, qualifying_terms=None, term_weights=None):
        # The shared graph calls hybrid(); uploaded documents use lexical BM25.
        from rag.retrieval.search import RankedChunk

        query = set(self.tokenize(question))
        qualifying = query if qualifying_terms is None else qualifying_terms
        term_weights = term_weights or {}
        scores = []
        for index, count in enumerate(self.counts):
            matches = query.intersection(count)
            if len(matches & qualifying) < minimum_matches:
                continue
            norm = 1.2 * (0.25 + 0.75 * self.lengths[index] / self.average)
            score = 0
            for word in matches:
                df = self.frequency[word]
                idf = math.log1p((len(self.rows) - df + 0.5) / (df + 0.5))
                score += term_weights.get(word, 1) * idf * count[word] * 2.2 / (count[word] + norm)
            if score > 0:
                scores.append((score, index))
        ranked = sorted(scores, key=lambda item: (-item[0], item[1]))[:5]
        return [
            RankedChunk(
                row["chunk_id"], row["doc_id"], row["source_filename"],
                row["pdf_sha256"], row["page"], tuple(row["heading_path"]),
                row["source_text"], row["chunk_text"], rank, score, "bm25",
            )
            for rank, (score, index) in enumerate(ranked, 1)
            for row in (self.rows[index],)
        ]

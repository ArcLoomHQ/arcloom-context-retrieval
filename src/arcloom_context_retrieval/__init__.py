"""Retrieval components using only the public ArcLoom context API."""

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import replace

from arcloom.quota import reserve
from arcloom_context import ContextPlugin


def _terms(text):
    for token in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*|[\u3400-\u9fff]+", text.casefold()):
        if "\u3400" <= token[0] <= "\u9fff" and len(token) > 1:
            yield from (token[index:index + 2] for index in range(len(token) - 1))
        else:
            yield token


class HashEmbedding:
    """Offline character n-grams, deterministic across processes and Python versions."""

    def __init__(self, dimensions=512):
        if type(dimensions) is not int or dimensions < 2:
            raise ValueError("Expected at least two dimensions")
        self.dimensions = dimensions

    def __call__(self, text):
        vector = [0.0] * self.dimensions
        text = " ".join(text.casefold().split())
        parts = Counter(text[start:start + width] for width in (1, 2, 3)
                        for start in range(len(text) - width + 1))
        for part, count in parts.items():
            digest = hashlib.blake2b(part.encode(), digest_size=8).digest()
            vector[int.from_bytes(digest, "little") % self.dimensions] += count
        return vector


def _encode(embed, text):
    with reserve("embedding", getattr(embed, "name", type(embed).__name__)) as ticket:
        ticket.dispatch()
        return _unit(embed(text))


def _unit(vector):
    values = tuple(vector)
    if not values or not all(type(value) in (float, int) and math.isfinite(value) for value in values):
        raise ValueError("Expected a nonempty vector of finite numbers")
    scale = max(map(abs, values))
    if not scale:
        return values
    scaled = [value / scale for value in values]
    length = math.hypot(*scaled)
    return tuple(value / length for value in scaled)


class HybridRetriever:
    """Combine query term coverage and nonnegative cosine similarity."""

    name = "hybrid@1"

    def __init__(self, k=3, *, weight=0.5, embed=None, min_score=0.0,
                 sources=("document", "retrieved", "artifact")):
        if type(k) is not int or k < 1:
            raise ValueError("Expected positive k")
        for value in (weight, min_score):
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError("Expected a weight and threshold in [0, 1]")
        self.k = k
        self.weight = weight
        self.embed = HashEmbedding() if embed is None else embed
        self.min_score = min_score
        self.sources = frozenset(sources)

    def __call__(self, context, items):
        candidates = [item for item in items if item.removable and item.source in self.sources]
        if not candidates:
            return items
        query = context.task.request
        terms = set(_terms(query))
        vector = _encode(self.embed, query) if self.weight else ()
        scores = {}
        for item in candidates:
            text = item.content if isinstance(item.content, str) else json.dumps(
                item.content, ensure_ascii=False, sort_keys=True,
            )
            overlap = len(terms.intersection(_terms(text))) / max(1, len(terms))
            cosine = 0.0
            if self.weight:
                other = _encode(self.embed, text)
                if len(vector) != len(other):
                    raise ValueError("Mismatched embedding dimensions")
                cosine = max(0.0, min(1.0, math.fsum(a * b for a, b in zip(vector, other))))
            score = self.weight * cosine + (1 - self.weight) * overlap
            if score > 0 and score >= self.min_score:
                scores[item.key] = score
        winners = set(sorted(scores, key=scores.get, reverse=True)[:self.k])
        output = []
        for item in items:
            if item.key in winners:
                output.append(replace(item, priority=item.priority + round(100 * scores[item.key])))
            elif not item.removable or item.source not in self.sources:
                output.append(item)
        return tuple(output)


class KeywordRetriever(HybridRetriever):
    name = "keyword@1"

    def __init__(self, k=3, **options):
        super().__init__(k, weight=0, **options)


class VectorRetriever(HybridRetriever):
    name = "vector@1"

    def __init__(self, k=3, **options):
        super().__init__(k, weight=1, **options)


keyword = ContextPlugin("retriever", "keyword", "1", KeywordRetriever)
vector = ContextPlugin("retriever", "vector", "1", VectorRetriever)
hybrid = ContextPlugin("retriever", "hybrid", "1", HybridRetriever)

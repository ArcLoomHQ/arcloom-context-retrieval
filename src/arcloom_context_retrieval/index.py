"""Revision-aware small-corpus retrieval. No network access at query time."""

import math
from threading import RLock

from arcloom_context import ContextItem
from . import _encode


class LocalEncoder:
    """Run a separately provisioned BGE encoder with CLS pooling, on CPU only."""

    def __init__(self, directory, limit=512):
        from pathlib import Path
        from tokenizers import Tokenizer
        import onnxruntime

        if type(limit) is not int or not 1 <= limit <= 512:
            raise ValueError("Expected 1..512 tokens")
        self.tokenizer = Tokenizer.from_file(str(Path(directory) / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=limit)
        settings = onnxruntime.SessionOptions()
        settings.intra_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(str(Path(directory) / "model_quantized.onnx"),
                                                     settings, providers=["CPUExecutionProvider"])

    def __call__(self, text):
        import numpy as np

        encoded = self.tokenizer.encode(text)
        inputs = {"input_ids": encoded.ids, "attention_mask": encoded.attention_mask,
                  "token_type_ids": encoded.type_ids}
        feeds = {item.name: np.asarray([inputs[item.name]], dtype=np.int64)
                 for item in self.session.get_inputs()}
        output = self.session.run(None, feeds)[0]
        return (output[0, 0] if output.ndim == 3 else output[0]).tolist()


class Index:
    """One trusted ingestion authority per index. Recheck scope before each search and read."""

    def __init__(self, embed, *, width=400, overlap=40, authorize=None):
        self.authorize = authorize
        if type(width) is not int or type(overlap) is not int or not 0 <= overlap < width:
            raise ValueError("Expected 0 <= overlap < width")
        self.embed, self.width, self.overlap = embed, width, overlap
        self._docs = {}
        self._revisions = {}
        self._lock = RLock()

    def put(self, tenant, doc, version, text, readers):
        if isinstance(readers, str):
            raise TypeError("Expected a collection of authorized readers")
        readers = frozenset(readers)
        if not tenant or not doc or not readers or not text or type(version) is not int or version < 1:
            raise ValueError("Expected tenant, document, version, content and readers")
        chunks = []
        start = 0
        while start < len(text):
            stop = min(start + self.width, len(text))
            if stop < len(text):
                boundary = text.rfind("\n", start + self.overlap + 1, stop)
                if boundary > 0:
                    stop = boundary + 1
            snippet = text[start:stop]
            chunks.append((start, stop, _encode(self.embed, snippet)))
            if stop == len(text):
                break
            start = stop - self.overlap
        with self._lock:
            key = (tenant, doc)
            if version <= self._revisions.get(key, 0):
                raise ValueError("Stale version")
            self._revisions[key] = version
            self._docs[key] = (version, text, readers, chunks)

    def delete(self, tenant, doc, version):
        with self._lock:
            key = (tenant, doc)
            if self._revisions.get(key) != version:
                raise ValueError("Stale version")
            return self._docs.pop(key, None) is not None

    def read(self, tenant, user, doc, version, start, stop):
        with self._lock:
            current, text, readers, _ = self._docs[tenant, doc]
            if (user not in readers or version != current or
                    self.authorize is not None and self.authorize(tenant,user,doc,current) is not True):
                raise PermissionError("Unavailable segment")
            if not 0 <= start < stop <= len(text):
                raise ValueError("Invalid segment")
            return text[start:stop]

    def search(self, tenant, user, query, k=3, *, rerank=None):
        if type(k) is not int or k < 1:
            raise ValueError("Expected positive k")
        vector = _encode(self.embed, query)
        hits = []
        with self._lock:
            for (owner, doc), (revision, text, readers, chunks) in self._docs.items():
                if owner != tenant or user not in readers:
                    continue
                if self.authorize is not None and self.authorize(tenant,user,doc,revision) is not True:
                    continue
                for start, stop, other in chunks:
                    if len(other) != len(vector):
                        raise ValueError("Mismatched index dimensions")
                    score = math.fsum(a * b for a, b in zip(vector, other))
                    if rerank:
                        score = rerank(query, text[start:stop], score)
                    if not math.isfinite(score):
                        raise ValueError("Invalid rank")
                    hits.append((-score, doc, revision, start, stop))
            result, used = [], set()
            for score, doc, version, start, stop in sorted(hits):
                content = self.read(tenant, user, doc, version, start, stop)
                if content in used:
                    continue
                used.add(content)
                meta = dict(tenant_id=tenant, user_id=user, document=doc, version=version,
                            start=start, stop=stop, relevance=-score)
                result.append(ContextItem(f"doc:{doc}:{version}:{start}", content, "retrieved", metadata=meta))
                if len(result) == k:
                    break
            return tuple(result)

    def provider(self, tenant, user, k=3):
        index = self
        class ScopedProvider:
            name = "indexed@1"
            def validate_session(self, session):
                if (session.store.tenant_id, session.store.user_id) != (tenant, user):
                    raise PermissionError("Index scope mismatch")
            def revalidate(self, batch):
                for item in batch:
                    meta = item.metadata
                    index.read(tenant, user, meta["document"], meta["version"], meta["start"], meta["stop"])
                return True

            def __call__(self, context):
                return index.search(tenant, user, context.task.request, k)
        return ScopedProvider()

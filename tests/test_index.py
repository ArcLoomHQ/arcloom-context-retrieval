import unittest
from arcloom_context_retrieval import HashEmbedding
from arcloom_context_retrieval.index import Index


class IndexTests(unittest.TestCase):
    def test_version_replacement_and_revocation(self):
        idx = Index(HashEmbedding(), width=6, overlap=1)
        idx.put("org", "file", 1, "hello\nworld", ["alice"])
        self.assertFalse(idx.search("org", "bob", "hello"))
        self.assertFalse(idx.search("other", "alice", "hello"))
        old = idx.search("org", "alice", "hello", 1)[0]
        self.assertEqual(old.metadata["version"], 1)
        idx.put("org", "file", 2, "new", ["bob"])
        with self.assertRaises(PermissionError):
            idx.read("org", "alice", "file", 1, 0, 3)
        self.assertFalse(idx.search("org", "alice", "hello"))
        self.assertEqual(idx.search("org", "bob", "new")[0].content, "new")
        idx.delete("org", "file", 2)
        with self.assertRaises(ValueError):
            idx.put("org", "file", 1, "old", ["alice"])
        self.assertFalse(idx.search("org", "bob", "new"))

    def test_dedup_and_permission_before_rerank(self):
        idx = Index(HashEmbedding())
        for doc in ("b", "a"):
            idx.put("t", doc, 1, "same", ["me"])
        idx.put("t","hidden",1,"never",["other"])
        seen = []
        matches = idx.search("t", "me", "q", rerank=lambda q, text, score: seen.append(text) or 1)
        self.assertEqual(seen, ["same", "same"])
        self.assertEqual([hit.metadata["document"] for hit in matches], ["a"])

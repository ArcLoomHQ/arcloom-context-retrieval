import unittest

from arcloom.contracts import Context, Task
from arcloom_context import ContextItem, ContextPipeline, Documents, PermissionFilter
from arcloom_context_retrieval import HashEmbedding, HybridRetriever, KeywordRetriever, VectorRetriever


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.view = Context(Task("id", "退货"), (), ())
        self.items = (
            ContextItem("term", "退货", "document"), ContextItem("meaning", "退款", "document"),
            ContextItem("pin", "unrelated", "document", removable=False), ContextItem("note", "misc"),
        )

    def test_keyword_matches_cjk_and_preserves_required_and_other_sources(self):
        found = KeywordRetriever()(self.view, self.items)
        self.assertEqual([item.key for item in found], ["term", "pin", "note"])
        self.assertEqual(found[0].priority, 150)

    def test_semantic_vector_and_hybrid_weight_change_winner(self):
        items = (ContextItem("term", "退货地址", "document"), *self.items[1:])
        vectors = {"退货": [1, 0], "退款": [8, 0], "退货地址": [0, 1]}
        for retriever, expected in (
            (VectorRetriever(1, embed=vectors.get), "meaning"),
            (HybridRetriever(1, embed=vectors.get, weight=0.2), "term"),
            (HybridRetriever(1, embed=vectors.get, weight=0.8), "meaning"),
        ):
            self.assertEqual(retriever(self.view, items)[0].key, expected)

    def test_permission_filter_precedes_embedding(self):
        seen = []

        def embed(text):
            seen.append(text)
            return [1.0]

        records = [{"key": "one", "content": "visible", "metadata": {"tenant_id": "lab"}},
                   {"key": "two", "content": "hidden", "metadata": {"tenant_id": "elsewhere"}}]
        policy = ContextPipeline(limit=1000, reserve_output=100, providers=[Documents(records)],
                                 filters=[PermissionFilter("lab")], retriever=VectorRetriever(embed=embed))
        self.assertEqual(policy.prepare(self.view, model=object(), run_id="r").context.references, {"one": "visible"})
        self.assertEqual(seen, ["退货", "visible"])

    def test_empty_zero_inconsistent_and_nonfinite_embeddings(self):
        for bad in ([], [float("nan")], [True], [1, 2]):
            with self.assertRaises(ValueError):
                VectorRetriever(embed=lambda text: [1] if text == "退货" else bad)(self.view, self.items)
        self.assertEqual(VectorRetriever(embed=lambda text: [0])(self.view, self.items), self.items[2:])

    def test_stable_top_k_and_hash_default(self):
        self.assertEqual(HashEmbedding()("hello"), HashEmbedding()("HELLO"))
        self.assertEqual(VectorRetriever(k=1)(self.view, self.items)[0].key, "term")
        equal = (ContextItem("a", "退货", "document"), ContextItem("b", "退货", "document"))
        self.assertEqual(HybridRetriever(k=1)(self.view, equal)[0].key, "a")
        for bad in ({"k": 0}, {"weight": 2}, {"min_score": float("nan")}):
            with self.assertRaises(ValueError):
                HybridRetriever(**bad)

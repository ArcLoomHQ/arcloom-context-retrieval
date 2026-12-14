import unittest
from arcloom.contracts import Task, Context
from arcloom_context import ContextPipeline
from arcloom_context_retrieval import HashEmbedding
from arcloom_context_retrieval.index import Index


class Revocation(unittest.TestCase):
    def test_check_origin_even_when_derived_index_has_not_refreshed(self):
        grants = {("lab","bob","policy",1)}
        idx = Index(HashEmbedding(),authorize=lambda *ref: ref in grants)
        idx.put("lab","policy",1,"approved reference",["bob"])
        view = Context(Task("q","reference"),(),())
        policy = ContextPipeline(limit=1024,reserve_output=128,providers=[idx.provider("lab","bob")])
        plan = policy.prepare(view,model=object(),run_id="r")
        self.assertTrue(plan.context.references)
        self.assertTrue(plan.revalidate())
        grants.clear()
        self.assertFalse(plan.revalidate())
        rows = idx.search("lab","bob","reference",rerank=lambda *args:self.fail())
        self.assertFalse(rows)
        self.assertFalse(policy.prepare(view,model=object(),run_id="r2").context.references)

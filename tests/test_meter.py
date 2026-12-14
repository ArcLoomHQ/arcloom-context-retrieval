import unittest

from arcloom.control import activate, RunControl, RunStopped
from arcloom.quota import Ledger, Limit, Rate
from arcloom_context_retrieval import HashEmbedding
from arcloom_context_retrieval.index import Index


class MeterTests(unittest.TestCase):
    def test_second_search_has_no_credits(self):
        index = Index(HashEmbedding())
        index.put("t", "id", 1, "example", ["user"])
        cap = Limit(0, 3, 1)
        ledger = Ledger(tenant=cap, user=cap, run=cap, rates={
            ("embedding", "HashEmbedding"): Rate(fixed=3)})
        account = ledger.account("t", "user", "run")
        with activate(RunControl(account=account)):
            self.assertTrue(index.search("t", "user", "example"))
            with self.assertRaisesRegex(RunStopped, "quota_cost_limit"):
                index.search("t", "user", "second")
        self.assertEqual(account.report()["cost"], 3)

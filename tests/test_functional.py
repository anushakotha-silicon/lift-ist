import unittest
from istbench.runner import run
from istbench.backend import MockBackend

class FunctionalTests(unittest.TestCase):
    def test_clean(self):
        r=run(["cpu"],["matmul","attention","normalization","memory_copy","elementwise","pipeline"],1,16)
        self.assertTrue(r["complete"])
        self.assertTrue(all(x["status"]=="pass" for x in r["results"]))
    def test_injected(self):
        r=run(["cpu"],["matmul"],1,16,inject=("cpu","matmul"),backend=MockBackend())
        self.assertEqual(r["results"][0]["status"],"mismatch")
        self.assertEqual(len(r["diagnostics"]),2)
        self.assertTrue(all(not x["physical_test"] for x in r["diagnostics"]))
    def test_invalid(self):
        with self.assertRaises(ValueError):
            run(["cpu"],["matmul"],0,16)

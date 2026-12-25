import json
import unittest
from context import ROOT, collect, load_catalog


class ContextTests(unittest.TestCase):
    def test_example(self):
        example = json.loads((ROOT / "example.json").read_text(encoding="utf-8"))
        self.assertEqual(collect(example["query"]), example)

    def test_catalog(self):
        rows = load_catalog()
        self.assertEqual(len(rows), len({r["id"] for r in rows}))
        for r in rows:
            self.assertTrue(r["size"] > 0 and r["price_rub"] > 0 and r["stock"] >= 0)

    def test_invalid_inputs(self):
        for bad in [None, [], {}, {"amount": True, "unit": "г", "ingredient": "рис"},
                    {"amount": 12, "unit": "г", "ingredient": "рис", "exclude": "соя"}]:
            self.assertEqual(collect(bad)["status"], "invalid")

    def test_other_forms(self):
        for name, sku, unit in [("гречки", "B1", "г"), ("йогурта", "Y1", "г"),
                                ("молока", "M1", "мл")]:
            q = {"ingredient": name, "unit": unit, "amount": 100}
            self.assertIn(sku, [r["id"] for r in collect(q)["items"]])

    def test_preserve_fields(self):
        rows = load_catalog()
        for row in rows:
            q = {"ingredient": row["ingredient"], "amount": 1, "unit": row["unit"]}
            items = collect(q)["items"]
            found = [i for i in items if i["id"] == row["id"]]
            self.assertEqual(len(found), int(row["stock"] > 0))
            for item in found:
                self.assertEqual({k: item[k] for k in row}, row)


if __name__ == "__main__":
    unittest.main()

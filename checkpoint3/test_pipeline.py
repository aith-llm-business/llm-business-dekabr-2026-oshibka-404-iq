"""Offline regression tests. No network traffic or real API credentials."""
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import benchmark
import pipeline
from check_answer import is_correct, parse_answer

HERE = Path(__file__).resolve().parent
FAKE_ENV = {
    "OPENAI_BASE_URL": "https://example.invalid/v1",
    "OPENAI_API_KEY": "test-key-not-a-secret",
}


def response_bytes(text, finish="stop", usage=None, model="test-model", provider=None):
    """Simulated OpenAI-compatible response with the historical output content."""
    return io.BytesIO(json.dumps({
        "model": model,
        "provider": provider,
        "usage": usage,
        "choices": [{"message": {"content": text}, "finish_reason": finish}],
    }, ensure_ascii=False).encode("utf-8"))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.cases = {case["id"]: case for case in benchmark.load_cases()}
        self.query = benchmark.request(self.cases["01"])
        self.expected = pipeline.context_answer(pipeline.collect(self.query))

    def test_replay_all_saved_runs(self):
        """Replay recorded answers, not live inference; compare statuses and payloads."""
        rows = [json.loads(line) for line in
                (HERE / "runs_anonymized.jsonl").read_text(encoding="utf-8").splitlines()]
        expected_pairs = {(model, cid) for model in benchmark.MODELS for cid in self.cases}
        self.assertEqual(len(rows), len(expected_pairs))
        self.assertEqual({(r["model"], r["case_id"]) for r in rows}, expected_pairs)
        for row in rows:
            with self.subTest(model=row["model"], case=row["case_id"]), \
                 patch.object(pipeline, "load_env", return_value=FAKE_ENV), \
                 patch.object(pipeline, "urlopen", return_value=response_bytes(
                     row["answer"], finish=row["finish_reason"],
                     usage=row.get("usage"), model=row["returned_model"],
                     provider=row.get("provider"))) as transport:
                record = benchmark.run_case(self.cases[row["case_id"]], row["model"])
                transport.assert_called_once()
                req = transport.call_args.args[0]
                self.assertEqual(transport.call_args.kwargs["timeout"], 120)
                self.assertEqual(req.full_url, "https://example.invalid/v1/chat/completions")
                payload = json.loads(req.data)
                self.assertEqual(payload["model"], row["model"])
                self.assertEqual(payload["max_tokens"], 1000)
                # The manually defined benchmark answer is not sent to the model.
                self.assertEqual(payload["messages"], [
                    {"role": "system", "content": pipeline.PROMPT},
                    {"role": "user", "content": json.dumps(row["context"], ensure_ascii=False)},
                ])
                self.assertEqual(set(payload), {"model", "max_tokens", "messages"})
                for key in ("query", "context", "model", "returned_model", "provider",
                            "usage", "answer", "finish_reason", "parsed_answer",
                            "cost_usd_reported", "api_calls", "pipeline_status",
                            "recommendation", "case_id", "group", "expected", "solved", "status"):
                    self.assertEqual(record.get(key), row.get(key), key)
                self.assertGreaterEqual(record["duration_s"], 0)

    def simulate(self, content, finish="stop", usage=None):
        with patch.object(pipeline, "load_env", return_value=FAKE_ENV), \
             patch.object(pipeline, "urlopen", return_value=response_bytes(
                 content, finish=finish, usage=usage)) as transport:
            result = pipeline.run_pipeline(self.query, "test-model")
        transport.assert_called_once()
        return result

    def test_wrong_price_not_recommended(self):
        answer = dict(self.expected, cost_rub=1)
        result = self.simulate(json.dumps(answer), usage={"prompt_tokens": 10,
                               "completion_tokens": 20, "cost": 0.001})
        self.assertEqual(result["pipeline_status"], "incorrect")
        self.assertIsNone(result["recommendation"])
        self.assertEqual(result["cost_usd_reported"], 0.001)

    def test_malformed_and_nonobject_answers(self):
        for content in ("not json", "[]", None, '{"status":'):
            with self.subTest(content=content):
                result = self.simulate(content)
                self.assertEqual(result["pipeline_status"], "invalid_response")
                self.assertIsNone(result["recommendation"])
                self.assertEqual(result["api_calls"], 1)

    def test_length_limit_not_accepted(self):
        result = self.simulate(json.dumps(self.expected), finish="length")
        self.assertEqual(result["pipeline_status"], "incorrect")
        self.assertIsNone(result["recommendation"])

    def test_http_error_preserves_usage(self):
        usage = {"prompt_tokens": 10, "completion_tokens": 0, "cost": 0.0001}
        error = HTTPError("https://example.invalid", 429, "Too Many Requests", {},
                          io.BytesIO(json.dumps({"usage": usage}).encode()))
        with patch.object(pipeline, "load_env", return_value=FAKE_ENV), \
             patch.object(pipeline, "urlopen", side_effect=error):
            result = pipeline.run_pipeline(self.query, "test-model")
        self.assertEqual(result["pipeline_status"], "api_error")
        self.assertEqual(result["http_code"], 429)
        self.assertEqual(result["usage"], usage)
        self.assertEqual(result["cost_usd_reported"], 0.0001)
        self.assertIsNone(result["recommendation"])

    def test_timeout_and_connection_error(self):
        for error in (TimeoutError(), URLError("offline")):
            with self.subTest(error=type(error).__name__), \
                 patch.object(pipeline, "load_env", return_value=FAKE_ENV), \
                 patch.object(pipeline, "urlopen", side_effect=error):
                result = pipeline.run_pipeline(self.query, "test-model")
                self.assertEqual(result["pipeline_status"], "connection_error")
                self.assertEqual(result["api_calls"], 1)
                self.assertIsNone(result["usage"])
                self.assertIsNone(result["cost_usd_reported"])
                self.assertIsNone(result["recommendation"])

    def test_parser_and_types(self):
        text = json.dumps(self.expected, ensure_ascii=False)
        self.assertEqual(parse_answer(text), self.expected)
        self.assertEqual(parse_answer("```json\n" + text + "\n```"), self.expected)
        with self.assertRaises(ValueError):
            parse_answer(text + " explanation")
        self.assertFalse(is_correct(dict(self.expected, packs=True), self.expected))
        self.assertFalse(is_correct(dict(self.expected, extra="x"), self.expected))


if __name__ == "__main__":
    unittest.main(verbosity=2)

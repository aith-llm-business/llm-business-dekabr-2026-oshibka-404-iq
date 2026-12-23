import argparse
import csv
import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError

from pipeline import ROOT, run_pipeline
from evaluate import request
from check_answer import expected_answer, parse_answer, is_correct

MODELS = [
    "amazon/nova-micro-v1",
    "claude-haiku-5-5",
    "openai/gpt-oss-20b"
]


def load_cases():
    with (ROOT / "checkpoint2" / "cases.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        return list(csv.DictReader(file))


def run_case(case, model):
    query = request(case)
    expected = expected_answer(case)
    record = run_pipeline(query, model)

    record["case_id"] = case["id"]
    record["group"] = case["group"]
    record["expected"] = expected

    record["solved"] = (
        record["pipeline_status"] == "ok"
        and is_correct(record["parsed_answer"], expected)
    )

    if record["solved"]:
        record["status"] = "solved"
    elif record["pipeline_status"] == "ok":
        record["status"] = "incorrect"
    else:
        record["status"] = record["pipeline_status"]

    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", default="runs.jsonl")
    args = parser.parse_args()

    cases = load_cases()

    if args.limit is not None:
        if args.limit <= 0:
            parser.error("--limit должен быть больше нуля")
        cases = cases[:args.limit]

    if args.dry_run:
        for case in cases:
            request(case)
            expected_answer(case)

        print("Тестовых запросов:", len(cases))
        print("Моделей:", len(MODELS))
        print("Всего запусков:", len(cases) * len(MODELS))
        print("API-запросы не выполнялись.")
        return

    path = Path(__file__).parent / args.output

    with path.open("x", encoding="utf-8") as file:
        for model in MODELS:
            for case in cases:
                record = run_case(case, model)

                file.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )
                file.flush()

                print(
                    model,
                    case["id"],
                    record["status"],
                    record["duration_s"],
                    flush=True
                )

    print("Журнал сохранён:", path)


if __name__ == "__main__":
    main()

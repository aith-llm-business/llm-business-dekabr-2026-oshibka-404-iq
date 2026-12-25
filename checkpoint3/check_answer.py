import json
import re


def expected_answer(case):
    answer = {
        "status": case["status"],
        "item_id": None,
        "packs": None,
        "cost_rub": None,
        "choices": []
    }

    if case["status"] == "ok":
        sku, packs, cost = case["items"].split()[0].split(":")
        answer.update(
            item_id=sku,
            packs=int(packs),
            cost_rub=int(cost)
        )

    if case["status"] == "clarify":
        answer["choices"] = case["choices"].split("|")

    return answer


def parse_answer(text):
    if not isinstance(text, str):
        raise ValueError("Ответ не является текстом")

    text = text.strip()

    fenced = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        text,
        flags=re.DOTALL | re.IGNORECASE
    )

    if fenced:
        text = fenced.group(1)

    answer = json.loads(text)

    if not isinstance(answer, dict):
        raise ValueError("Ожидался JSON-объект")

    return answer


def is_correct(answer, expected):
    return (
        answer.keys() == expected.keys()
        and all(
            type(answer[k]) is type(expected[k])
            and answer[k] == expected[k]
            for k in expected
        )
    )

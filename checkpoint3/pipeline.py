import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "checkpoint2"))

from context import collect
from check_answer import parse_answer, is_correct

PROMPT = (
    "Ты помощник покупателя продуктового магазина. "
    "Используй только предоставленные данные. "
    "Если статус ok, выбери самый дешёвый вариант "
    "по полной стоимости покупки. При равной "
    "стоимости выбери первый вариант. "
    "При другом статусе сообщи о соответствующей "
    "проблеме или предложи варианты уточнения. "
    "Не выдумывай товары, цены и наличие. "
    "Верни JSON с полями status, item_id, packs, "
    "cost_rub, choices. Если товар не выбран, "
    "укажи null для item_id, packs и cost_rub. "
    "Если уточнение не требуется, choices — пустой список. "
    "Сохраняй исходный статус из контекста и порядок "
    "вариантов уточнения. "
    "Верни только один корректный JSON-объект. "
    "Не добавляй Markdown, комментарии, объяснения "
    "или любой другой текст до или после JSON."
)


def load_env():
    return dict(
        line.split("=", 1)
        for line in (ROOT / ".env").read_text(
            encoding="utf-8"
        ).splitlines()
        if "=" in line and not line.startswith("#")
    )


def context_answer(context):
    answer = {
        "status": context["status"],
        "item_id": None,
        "packs": None,
        "cost_rub": None,
        "choices": context.get("choices", [])
    }

    if context["status"] == "ok":
        item = context["items"][0]
        answer.update(
            item_id=item["id"],
            packs=item["packs"],
            cost_rub=item["cost_rub"]
        )

    return answer


def recommendation(context):
    status = context["status"]

    if status == "ok":
        item = context["items"][0]
        return (
            f"{item['name']}: {item['packs']} уп., "
            f"общая стоимость {item['cost_rub']} руб."
        )

    if status == "clarify":
        return "Уточните ингредиент: " + ", ".join(context["choices"])

    return {
        "covered": "Докупать продукт не требуется.",
        "no_match": "Нет подходящих товаров с заданными ограничениями.",
        "not_found": "Ингредиент не найден в каталоге.",
        "wrong_unit": "Уточните единицу измерения.",
        "invalid": "Проверьте параметры запроса.",
        "unknown_restriction": "Уточните пищевое ограничение."
    }.get(status, "Не удалось подобрать товар.")


def run_pipeline(query, model):
    start = time.perf_counter()

    record = {
        "model": model,
        "query": query,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "max_tokens": 1000,
        "api_calls": 0,
        "usage": None,
        "answer": None,
        "cost_usd_reported": None,
        "recommendation": None
    }

    try:
        context = collect(query)
        record["context"] = context
        env = load_env()

        payload = {
            "model": model,
            "max_tokens": 1000,
            "messages": [
                {"role": "system", "content": PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(context, ensure_ascii=False)
                }
            ]
        }

        req = Request(
            env["OPENAI_BASE_URL"].rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": "Bearer " + env["OPENAI_API_KEY"],
                "Content-Type": "application/json"
            }
        )

        record["api_calls"] = 1

        with urlopen(req, timeout=120) as response:
            result = json.load(response)

        record["usage"] = result.get("usage")
        record["returned_model"] = result.get("model")
        record["provider"] = result.get("provider")
        record["request_id"] = result.get("id")

        choice = result["choices"][0]
        record["answer"] = choice["message"].get("content")
        record["finish_reason"] = choice.get("finish_reason")

        try:
            answer = parse_answer(record["answer"])
            record["parsed_answer"] = answer

            if (
                record["finish_reason"] == "stop"
                and is_correct(answer, context_answer(context))
            ):
                record["pipeline_status"] = "ok"
                record["recommendation"] = recommendation(context)
            else:
                record["pipeline_status"] = "incorrect"

        except ValueError:
            record["pipeline_status"] = "invalid_response"

    except HTTPError as error:
        record["pipeline_status"] = "api_error"
        record["http_code"] = error.code

        try:
            body = json.loads(error.read())
            if isinstance(body, dict):
                record["usage"] = body.get("usage")
        except Exception:
            pass

    except (URLError, TimeoutError):
        record["pipeline_status"] = "connection_error"

    except Exception as error:
        record["pipeline_status"] = "error"
        record["error_type"] = type(error).__name__

    usage = record.get("usage")

    if isinstance(usage, dict):
        record["cost_usd_reported"] = usage.get("cost")

    record["duration_s"] = round(
        time.perf_counter() - start, 4
    )

    return record


if __name__ == "__main__":
    example = json.loads(
        (ROOT / "checkpoint2" / "example.json").read_text(
            encoding="utf-8"
        )
    )

    result = run_pipeline(
        example["query"],
        "claude-haiku-5-5"
    )

    print(json.dumps(result, ensure_ascii=False, indent=2))

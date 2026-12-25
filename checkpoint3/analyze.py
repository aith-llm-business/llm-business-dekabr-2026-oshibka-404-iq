"""Recalculate checkpoint 3 metrics without API requests (standard library only)."""
import argparse
import csv
import json
from collections import Counter
from decimal import Decimal as D
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ("amazon/nova-micro-v1", "claude-haiku-5-5", "openai/gpt-oss-20b")
HAIKU = "claude-haiku-5-5"
PRICE_SOURCE = "https://platform.claude.com/docs/en/models/haiku-5-5/overview"
PRICE_DATE = "2026-12-23"
FIELDS = ("duration_s", "prompt_tokens", "completion_tokens", "total_tokens")
P = (D(".5"), D(".9"), D(".95"))


def q(values, p):
    values = sorted(D(v) for v in values)
    if not values:
        return None
    rank = (len(values)-1)*p
    lo = int(rank)
    hi = min(lo+1, len(values)-1)
    return values[lo] + (rank-lo)*(values[hi]-values[lo])


def valid_count(v):
    return v if type(v) is int and v >= 0 else None


def tokens(r):
    u = r.get("usage") or {}
    i, o = valid_count(u.get("prompt_tokens")), valid_count(u.get("completion_tokens"))
    t = i+o if i is not None and o is not None else None
    if t is not None and u.get("total_tokens") not in (None, t):
        raise ValueError(f"Token totals inconsistent: {r['model']} {r['case_id']}")
    return i, o, t


def cost(r, i, o):
    reported = (r.get("usage") or {}).get("cost")
    if reported is not None:
        c = D(str(reported))
        if not c.is_finite() or c < 0:
            raise ValueError("Invalid reported cost")
        if r.get("cost_usd_reported") != reported:
            raise ValueError("Reported cost fields disagree")
        return c, "api_reported"
    if r["model"] == HAIKU and i is not None and o is not None and i <= 100000:
        # Public standard global tariff; no cache breakdown was supplied.
        return (D(i)*D(".10") + D(o)*D(".50"))/1000000, "public_tariff_estimate"
    return None, "unknown"


def expected(case):
    a = dict(status=case["status"], item_id=None, packs=None, cost_rub=None, choices=[])
    if a["status"] == "ok":
        sku, packs, rub = case["items"].split()[0].split(":")
        a.update(item_id=sku, packs=int(packs), cost_rub=int(rub))
    if a["status"] == "clarify":
        a["choices"] = case["choices"].split("|")
    return a


def query_from(case):
    q = {k: case[k] for k in ("ingredient", "unit")}
    for k in ("amount", "home", "budget_rub"):
        if case[k]:
            q[k] = int(case[k])
    if case["exclude"]:
        q["exclude"] = case["exclude"].split("|")
    return q


def exact(a, b):
    return isinstance(a, dict) and a.keys() == b.keys() and all(
        type(a[k]) is type(b[k]) and a[k] == b[k] for k in b)


def validate(rows, cases):
    by_id = {c["id"]: c for c in cases}
    pairs = [(r["model"], r["case_id"]) for r in rows]
    if len(cases) != 36 or len(by_id) != 36:
        raise ValueError("Expected 36 unique checkpoint 2 cases")
    if len(pairs) != len(set(pairs)) or set(pairs) != {(m, c) for m in MODELS for c in by_id}:
        raise ValueError("Incomplete or duplicate model/case combinations")
    for r in rows:
        c = by_id[r["case_id"]]
        e = expected(c)
        if r["query"] != query_from(c) or r["expected"] != e or r["group"] != c["group"]:
            raise ValueError(f"Input/reference mismatch: {r['model']} {r['case_id']}")
        solved = (r["pipeline_status"] == "ok" and r.get("finish_reason") == "stop"
                  and exact(r.get("parsed_answer"), e))
        if solved != r["solved"] or solved != (r["status"] == "solved"):
            raise ValueError(f"Outcome mismatch: {r['model']} {r['case_id']}")


def reason(r):
    if r["solved"]:
        return ""
    if r.get("finish_reason") == "length":
        return "output_limit"
    ctx = (r.get("context") or {}).get("status")
    if ctx != r["expected"]["status"] and ctx is not None:
        return "context_mismatch"
    a = r.get("parsed_answer")
    if isinstance(a, dict):
        if a.get("status") != r["expected"]["status"]:
            return "status_mismatch"
        if a.get("choices") != r["expected"]["choices"]:
            return "choices_mismatch"
        return "other_schema_or_item_mismatch"
    return r["status"]


def fmt(x, digits=6):
    return "—" if x is None else f"{x:.{digits}f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_log = HERE / "runs_anonymized.jsonl"
    parser.add_argument("--log", type=Path, default=default_log)
    parser.add_argument("--cases", type=Path, default=HERE.parent/"checkpoint2"/"cases.csv")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    raw = args.log.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line, parse_float=D) for line in raw if line.strip()]
    cases = list(csv.DictReader(args.cases.open(encoding="utf-8", newline="")))
    validate(rows, cases)
    args.out.mkdir(parents=True, exist_ok=True)

    # Delete only the provider request identifier; retain synthetic inputs and usage.
    anon = args.out / "runs_anonymized.jsonl"
    clean = []
    for line in raw:
        if line.strip():
            r = json.loads(line)
            r.pop("request_id", None)
            clean.append(json.dumps(r, ensure_ascii=False))
    anon.write_text("\n".join(clean)+"\n", encoding="utf-8")

    records = []
    for r in rows:
        i, o, t = tokens(r)
        u = r.get("usage") or {}
        c, origin = cost(r, i, o)
        records.append(dict(
            model=r["model"], case_id=r["case_id"], group=r["group"],
            status=r["status"], solved=int(r["solved"]), reason=reason(r),
            provider=r.get("provider"), returned_model=r.get("returned_model"),
            started_at=r.get("started_at"), finish_reason=r.get("finish_reason"),
            duration_s=r.get("duration_s"), api_calls=r.get("api_calls"),
            prompt_tokens=i, completion_tokens=o, total_tokens=t,
            cached_tokens=valid_count((u.get("prompt_tokens_details") or {}).get("cached_tokens")),
            cache_write_tokens=valid_count((u.get("prompt_tokens_details") or {}).get("cache_write_tokens")),
            reasoning_tokens=valid_count((u.get("completion_tokens_details") or {}).get("reasoning_tokens")),
            cost_usd_reported=u.get("cost"), cost_usd=c, cost_source=origin))

    with (args.out/"run_costs.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

    md = [
        "# Результаты замера пайплайна", "",
        "Основной замер: 23.12.2026. По 36 одинаковых синтетических запросов на модель; "
        "всего 108 уникальных пар модель–запрос. Пробные прогоны не включены.",
        "",
        "Успех — точное совпадение пяти полей структурированного ответа "
        "(status, item_id, packs, cost_rub, choices) с эталоном cases.csv, "
        "корректное завершение и проверка ответа по собранному контексту. "
        "Для ok выбирается первый, самый дешёвый вариант из эталона; при остальных статусах товар не выбирается, а возвращается сообщение о ситуации или запрос уточнения.",
        "",
        "## Сводка", "",
        "| Модель | Запуски | Решено | Неверный ответ | Некорректный формат | Ошибки API/прочие | Доля решённых | Стоимость всех запусков, USD | USD/решённую задачу |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    summary = {}
    detail = []
    for m in MODELS:
        a = [r for r in records if r["model"] == m]
        n, hits = len(a), sum(r["solved"] for r in a)
        counts = Counter(r["status"] for r in a)
        cs = [r["cost_usd"] for r in a if r["cost_usd"] is not None]
        total = sum(cs, D(0)) if len(cs) == n else None
        rate = total/hits if total is not None and hits else None
        origins = Counter(r["cost_source"] for r in a)
        note = " (оценка)" if origins["public_tariff_estimate"] else ""
        errors = n-hits-counts["incorrect"]-counts["invalid_response"]
        md.append(f"| {m} | {n} | {hits} | {counts['incorrect']} | {counts['invalid_response']} | {errors} | {hits/n:.2%} | {fmt(total, 9)}{note} | {fmt(rate, 9)}{note} |")
        quants = {}
        for k in FIELDS:
            vs = [r[k] for r in a if r[k] is not None]
            qs = [q(vs, p) for p in P]
            quants[k] = dict(n=len(vs), missing=n-len(vs), total=sum(vs, D(0)),
                             p50=qs[0], p90=qs[1], p95=qs[2],
                             mean=sum(vs, D(0))/len(vs) if vs else None)
        groups = {}
        for g in dict.fromkeys(r["group"] for r in a):
            g_rows = [r for r in a if r["group"] == g]
            groups[g] = dict(n=len(g_rows), solved=sum(r["solved"] for r in g_rows))
        summary[m] = dict(n=n, solved=hits, success_rate=D(hits)/n,
                          statuses=dict(counts), quantiles=quants, groups=groups,
                          providers=dict(Counter(r["provider"] or "не указан" for r in a)),
                          costs=dict(origins), cost_set_usd=total, cost_per_solved_usd=rate,
                          cached_tokens=sum(r["cached_tokens"] or 0 for r in a),
                          cached_token_data_present=sum(r["cached_tokens"] is not None for r in a),
                          reasoning_tokens=sum(r["reasoning_tokens"] or 0 for r in a),
                          reasoning_token_data_present=sum(r["reasoning_tokens"] is not None for r in a))
        detail += ["", f"### {m}", "",
                   "| Показатель за запуск | n | Пропуски | p50 | p90 | p95 |",
                   "|---|---:|---:|---:|---:|---:|"]
        names = ("Время, с", "Входные токены", "Выходные токены", "Всего токенов")
        for k, label in zip(FIELDS, names):
            v = quants[k]
            digits = 4 if k=="duration_s" else 2
            detail.append(f"| {label} | {v['n']} | {v['missing']} | {fmt(v['p50'],digits)} | {fmt(v['p90'],digits)} | {fmt(v['p95'],digits)} |")
        detail += ["", "Провайдеры по журналу: " + "; ".join(f"{p}: {n}" for p,n in summary[m]["providers"].items()) + "."]
    md += ["", "## Квантили", "",
           "Линейная интерполяция по отсортированным значениям: ранг (n−1)×p, "
           "между соседними наблюдениями. Включены все запуски с измеренным показателем, "
           "в том числе неуспешные. Для общего числа токенов сначала сложены вход и выход каждого запуска. "
           "При n=36 p95 соответствует рангу 33,25 (индексация с нуля), то есть зависит от нескольких верхних наблюдений; "
           "это ориентир, а не гарантированное время ожидания на новых запросах."] + detail

    md += ["", "## Результаты по типам запросов", "",
           "| Модель | Обычные | Сложные | Граничные | Языковые |",
           "|---|---:|---:|---:|---:|"]
    for m in MODELS:
        groups = summary[m]["groups"]
        cells = [f"{groups[g]['solved']}/{groups[g]['n']}" for g in ("обычный", "сложный", "граница", "язык")]
        md.append("| " + m + " | " + " | ".join(cells) + " |")

    md += ["", "## Расходы API", "",
           "Для Nova и GPT-OSS используется поле usage.cost, возвращённое API. "
           "Детализация upstream_inference_cost уже содержится в этой сумме для наблюдаемых записей; "
           "добавлять её повторно нельзя. Для GPT-OSS тариф зависит от фактического провайдера; "
           "публичная минимальная цена модели не заменяет измеренную стоимость.",
           "",
           f"Для Claude Haiku API не вернул стоимость и разбивку кэша. Использована оценка по "
           f"[публичному тарифу Anthropic]({PRICE_SOURCE}), проверенному {PRICE_DATE}: "
           "0,10 USD/млн входных и 0,50 USD/млн выходных токенов для коротких запросов, "
           "весь вход условно по обычной ставке. Это не подтверждённые списания Disputa; "
           "при получении фактического тарифа расчёт следует уточнить.",
           "",
           "Источники тарифов и учёта (проверены 23.12.2026): "
           "[Nova Micro](https://openrouter.ai/amazon/nova-micro-v1), "
           "[GPT-OSS-20B](https://openrouter.ai/openai/gpt-oss-20b), "
           "[учёт стоимости OpenRouter](https://openrouter.ai/docs/cookbook/administration/usage-accounting).",
           "",
           "В стоимость решённой задачи входят расходы на все запуски, включая неуспешные. "
           "Платный поиск и внешние инструменты не используются; автоматические повторы не выполнялись. "
           "Один вызов на каждый запуск. Наблюдаемые поля стоимости не обязательно равны итоговым списаниям всей платформы Disputa.",
           "",
           "### Пример расчёта", ""]
    nova = next(r for r in rows if r["model"] == MODELS[0] and r["case_id"] == "01")
    i,o,_ = tokens(nova)
    c,origin = cost(nova,i,o)
    md += [
        f"Nova, кейс 01: {i} входных и {o} выходных токенов. "
        f"({i} × 0,035 + {o} × 0,14) / 1 000 000 = {fmt((D(i)*D('.035')+D(o)*D('.14'))/1000000,9)} USD "
        f"по публичному тарифу; стоимость из журнала — {fmt(c,9)} USD.",
        "",
        f"Для всего набора Nova: {fmt(summary[MODELS[0]]['cost_set_usd'],9)} / "
        f"{summary[MODELS[0]]['solved']} = {fmt(summary[MODELS[0]]['cost_per_solved_usd'],9)} USD за решённую задачу.",
        ""
    ]
    cached = next((r for r in rows if r["model"] == MODELS[2] and
                   (r.get("usage") or {}).get("prompt_tokens_details", {}).get("cached_tokens",0) > 0),None)
    if cached:
        u = cached["usage"]
        d = u.get("cost_details") or {}
        md += [f"Пример запроса с кэшем: GPT-OSS, кейс {cached['case_id']}, {cached.get('provider')}; "
               f"{u['prompt_tokens']} входных токенов (из них {u['prompt_tokens_details']['cached_tokens']} из кэша) "
               f"и {u['completion_tokens']} выходных. По детализации API вход стоит "
               f"{fmt(d.get('upstream_inference_prompt_cost'),9)} USD, выход — "
               f"{fmt(d.get('upstream_inference_completions_cost'),9)} USD; "
               f"возвращённая общая стоимость — {fmt(u.get('cost'),9)} USD. "
               "Кэш уже учтён в этой сумме.", ""]
    md += ["| Модель | Вход из кэша (наблюдаемые токены) | Запуски с данными кэша | reasoning (наблюдаемые токены) | Запуски с данными reasoning |",
           "|---|---:|---:|---:|---:|"]
    for m in MODELS:
        v=summary[m]
        md.append(f"| {m} | {v['cached_tokens'] if v['cached_token_data_present'] else '—'} | "
                  f"{v['cached_token_data_present']}/{v['n']} | "
                  f"{v['reasoning_tokens'] if v['reasoning_token_data_present'] else '—'} | "
                  f"{v['reasoning_token_data_present']}/{v['n']} |")
    md += ["", "Reasoning входит в выходные токены и не прибавляется повторно. "
           "При отсутствии детализации кэша или reasoning нельзя утверждать, что таких токенов не было.",
           "",
           "## Неуспешные запуски", "",
           "Причины классифицированы по журналу: контекст не совпал с эталоном, "
           "неверный статус, лишние/неверные choices, лимит генерации или иная ошибка формата.",
           "",
           "| Модель | № | Результат | Причина |", "|---|---|---|---|"]
    for r in records:
        if not r["solved"]:
            md.append(f"| {r['model']} | {r['case_id']} | {r['status']} | {r['reason']} |")
    md += ["", "Кейс 35 («молко») уже был известным ограничением сборки контекста: "
           "в журнале всех трёх моделей context.status = not_found, а эталон ожидает товар. "
           "Это сквозная ошибка пайплайна, а не доказательство неспособности всех LLM исправлять опечатки.",
           "",
           "Кейс 03 у GPT-OSS завершился по лимиту 1000 выходных токенов и не вернул JSON; "
           "затраты на него включены. В других случаях с choices даже подходящий статус "
           "не засчитывается, если нарушен заранее заданный протокол ответа.",
           "",
           "Для уточнения выбора модели нужен более широкий независимый набор, повторные прогоны и проверка поведения "
           "при рабочей нагрузке. Набор небольшой, учебный, последовательный, без параллельной нагрузки.",
           "",
           "## Воспроизведение", "",
           "Из корня репозитория: `python3 checkpoint3/analyze.py`. "
           "Используется обезличенный журнал (из него удалён идентификатор запроса у провайдера), "
           "исходные тесты checkpoint2/cases.csv и стандартная библиотека Python. "
           "API и ключ не нужны. Скрипт проверяет соответствие входов и эталонов файлу cases.csv и "
           "пересоздаёт таблицы квантилей, run_costs.csv и metrics.json.", ""]
    (args.out/"metrics.md").write_text("\n".join(md), encoding="utf-8")
    (args.out/"metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str)+"\n", encoding="utf-8")
    print(f"Проверено {len(rows)} уникальных запусков. Отчёты сохранены в {args.out}")
    for m,v in summary.items():
        print(f"{m}: {v['solved']}/{v['n']}, USD/решение={fmt(v['cost_per_solved_usd'], 9)}")


if __name__ == "__main__":
    main()

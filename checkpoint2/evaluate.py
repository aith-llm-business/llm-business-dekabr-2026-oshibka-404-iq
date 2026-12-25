"""Независимые эталоны заданы вручную в cases.csv."""
import csv
import sys
from context import ROOT, collect


def request(row):
    q = {k: row[k] for k in ("ingredient", "unit")}
    for k in ("amount", "home", "budget_rub"):
        if row[k]:
            q[k] = int(row[k])
    if row["exclude"]:
        q["exclude"] = row["exclude"].split("|")
    return q


def projection(response):
    return (response["status"], str(response.get("need", "")),
            " ".join(f"{i['id']}:{i['packs']}:{i['cost_rub']}" for i in response["items"]),
            "|".join(response.get("choices", [])))


def show(values):
    return " · ".join(v.replace("|", ", ") for v in values if v)


def run():
    with (ROOT / "cases.csv").open(encoding="utf-8", newline="") as file:
        cases = list(csv.DictReader(file))
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Пустой набор или повтор номера")
    baseline = "--baseline" in sys.argv
    groups = {}
    lines = []
    for case in cases:
        query = request(case)
        expected = tuple(case[k] for k in ("status", "need", "items", "choices"))
        response = collect(query, simple_forms=not baseline)
        actual = projection(response)
        passed = actual == expected and response["query"] == query
        groups.setdefault(case["group"], []).append(passed)
        lines.append(f"| {case['id']} | {case['ingredient'].strip() or '∅'} | "
                     f"{show(expected)} | {show(actual)} | {'да' if passed else 'нет'} |")
    n = len(cases)
    hits = sum(sum(g) for g in groups.values())
    summary = f"Совпало {hits} из {n} ({hits/n:.2%})."
    report = ["# Проверка сборки контекста", "", summary, ""]
    for group, flags in groups.items():
        report.append(f"- {group} — {sum(flags)} из {len(flags)}")
    report.extend(["", "В ячейках указаны статус, недостающее количество и варианты "
                   "в формате `ID:упаковки:рубли` либо варианты уточнения. "
                   "Все параметры запроса приведены в [cases.csv](cases.csv) под тем же номером.",
                   "", "| № | Ингредиент | Эталон | Факт | Зачёт |", "|---|---|---|---|---|",
                   *lines, ""])
    output = "\n".join(report)
    print(summary)
    print("Расхождения:", ", ".join(line.split("|")[1].strip()
                                    for line in lines if line.endswith("нет |")) or "нет")
    path = ROOT / ("baseline.md" if baseline else "results.md")
    if "--check" in sys.argv:
        if path.read_text(encoding="utf-8") != output:
            sys.exit("Результат отличается от сохранённого отчёта")
        print("Отчёт воспроизведён.")
    else:
        path.write_text(output, encoding="utf-8")


if __name__ == "__main__":
    run()

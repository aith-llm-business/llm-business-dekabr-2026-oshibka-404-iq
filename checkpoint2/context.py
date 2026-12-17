"""Поиск вариантов покупки одного ингредиента. Сеть и ключи не нужны."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ALIASES = {"гречневая крупа": "гречка", "томаты": "помидоры",
           "паста": "макароны", "яйцо": "яйца", "филе курицы": "куриное филе",
           "сливочное масло": "масло сливочное", "подсолнечное масло": "масло подсолнечное"}
AMBIGUOUS = {"масло": ["масло сливочное", "масло подсолнечное"],
             "филе": ["куриное филе", "треска"]}


def normalize(text):
    return " ".join(text.lower().replace("ё", "е").split())


def resolve(key, rows):
    """Точное совпадение приоритетно. Родительный падеж только для простых форм."""
    names = {r["ingredient"] for r in rows}
    if key in names or key in ALIASES:
        return ALIASES.get(key, key)
    forms = set()
    for name in names:
        if " " in name:
            continue
        if name.endswith("о"):
            genitive = name[:-1] + "а"
        elif name.endswith("ы"):
            genitive = name[:-1] + "ов"
        elif name.endswith("ка"):
            genitive = name[:-1] + "и"
        elif name[-1] in "бвгджзклмнпрстфхцчшщ":
            genitive = name + "а"
        else:
            continue
        if key == genitive:
            forms.add(name)
    return forms.pop() if len(forms) == 1 else key


def load_catalog():
    with (ROOT / "catalog.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key in ("size", "price_rub", "stock"):
            row[key] = int(row[key])
        row["tags"] = {"-": [], "?": None}.get(row["tags"], row["tags"].split("|"))
    return rows


def collect(query, *, simple_forms=True):
    """query — структурированная строка потребности из анкеты."""
    def result(status, **extra):
        return {"query": query, "status": status, "items": [], **extra}

    if not isinstance(query, dict) or set(query) - {
            "ingredient", "amount", "unit", "home", "budget_rub", "exclude"}:
        return result("invalid")
    raw = query.get("ingredient")
    amount, home, budget = (query.get("amount"), query.get("home", 0),
                            query.get("budget_rub"))
    unit = query.get("unit")
    exclude = query.get("exclude", [])
    if (not isinstance(raw, str) or not normalize(raw)
            or type(amount) is not int or amount <= 0
            or type(home) is not int or home < 0
            or ("budget_rub" in query and (type(budget) is not int or budget < 0))
            or unit not in ("г", "мл", "шт")
            or not isinstance(exclude, list) or not all(isinstance(t, str) for t in exclude)):
        return result("invalid")
    rows = load_catalog()
    banned = {normalize(t) for t in exclude}
    if banned - {tag for row in rows for tag in row["tags"] or []}:
        return result("unknown_restriction")
    key = normalize(raw)
    if key in AMBIGUOUS:
        return result("clarify", choices=AMBIGUOUS[key])
    key = resolve(key, rows) if simple_forms else ALIASES.get(key, key)
    matches = [r for r in rows if r["ingredient"] == key]
    if not matches:
        return result("not_found")
    if matches[0]["unit"] != unit:
        return result("wrong_unit")
    need = max(0, amount - home)
    if not need:
        return result("covered", need=0)
    items = []
    for row in matches:
        packs = (need + row["size"] - 1) // row["size"]
        cost = packs * row["price_rub"]
        if packs > row["stock"] or (budget is not None and cost > budget):
            continue
        if banned and (row["tags"] is None or banned.intersection(row["tags"])):
            continue
        items.append({**row, "packs": packs, "cost_rub": cost})
    items.sort(key=lambda i: (i["cost_rub"], i["id"]))
    return result("ok" if items else "no_match", need=need, items=items)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Передайте один JSON-запрос в кавычках.")
    try:
        request = json.loads(sys.argv[1])
    except json.JSONDecodeError:
        sys.exit("Ошибка формата JSON")
    print(json.dumps(collect(request), ensure_ascii=False, indent=2))

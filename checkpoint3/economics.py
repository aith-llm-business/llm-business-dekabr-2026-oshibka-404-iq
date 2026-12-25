"""Расчёт экономики по metrics.json, без API и сторонних библиотек."""
import argparse
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
LABELS = {
    "amazon/nova-micro-v1": "Amazon Nova Micro",
    "claude-haiku-5-5": "Claude Haiku 5.5",
    "openai/gpt-oss-20b": "GPT-OSS-20B",
}
COLORS = ["#187b76", "#93632a", "#425bc1", "#a42c4a"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compute(metrics, cfg):
    if set(metrics) != set(LABELS):
        raise ValueError("Ожидались метрики трёх моделей основного эксперимента")
    s = cfg["server"]
    if s["model"] != "openai/gpt-oss-20b":
        raise ValueError("Локальный расчёт обоснован именно для GPT-OSS-20B")
    load = cfg["pilot_households"] * cfg["sessions_per_household"] * cfg["ingredient_tasks_per_session"]
    if load <= 0 or cfg["usd_to_rub"] <= 0:
        raise ValueError("Нагрузка и курс должны быть положительными")
    apis = {}
    for model, result in metrics.items():
        n, solved = result["n"], result["solved"]
        if not (0 < solved <= n):
            raise ValueError(f"{model}: стоимость решённой задачи не определена")
        unit = float(result["cost_set_usd"]) * cfg["usd_to_rub"] / solved
        fixed = cfg["api_fixed_rub_per_month"]
        apis[model] = dict(n=n, solved=solved, success_rate=solved/n,
                           cost_set_rub=float(result["cost_set_usd"])*cfg["usd_to_rub"],
                           fixed_rub=fixed, variable_rub_per_solved=unit,
                           attempts_expected=load*n/solved,
                           monthly_rub=fixed+unit*load, full_rub_per_solved=fixed/load+unit)
    m = metrics[s["model"]]
    mean_in = float(m["quantiles"]["prompt_tokens"]["mean"])
    mean_out = float(m["quantiles"]["completion_tokens"]["mean"])
    q = m["solved"]/m["n"]
    hours = s["days_per_month"]*s["hours_per_day"]
    duration = mean_in/s["prefill_tokens_per_s"] + mean_out/s["decode_tokens_per_s"] + s["other_seconds_per_attempt"]
    effective_hours = hours*s["max_peak_utilization"]/s["peak_factor"]
    capacity = math.floor(effective_hours*3600*q/duration)
    amortization = s["purchase_rub"]/s["lifetime_months"]
    maintenance = s["maintenance_hours_per_month"]*s["maintenance_rub_per_hour"]
    idle_kwh = hours*s["idle_kw"]
    idle_cost = idle_kwh*s["electricity_rub_per_kwh"]
    fixed = amortization+s["placement_rub_per_month"]+maintenance+idle_cost
    incremental_kwh_per_attempt = (s["active_kw"]-s["idle_kw"])*duration/3600
    variable = (incremental_kwh_per_attempt*s["electricity_rub_per_kwh"]+s["external_rub_per_attempt"])/q
    if load > capacity:
        monthly = None
    else:
        monthly = fixed+variable*load
    comparisons = {}
    for name in (s["model"], min(apis,key=lambda k:apis[k]["variable_rub_per_solved"])):
        a=apis[name]
        diff=a["variable_rub_per_solved"]-variable
        x=(fixed-a["fixed_rub"])/diff if diff>0 else None
        comparisons[name]=dict(theoretical_cross_solved=x, within_capacity=x is not None and 0<=x<=capacity,
                               api_at_capacity_rub=a["fixed_rub"]+a["variable_rub_per_solved"]*capacity)
    return dict(pilot_solved_tasks=load, apis=apis, server=dict(
        mean_input_tokens=mean_in, mean_output_tokens=mean_out, assumed_success_rate=q,
        seconds_per_attempt=duration, hours=hours, effective_hours=effective_hours,
        capacity_solved=capacity, expected_attempts=load/q,
        amortization_rub=amortization, maintenance_rub=maintenance,
        idle_kwh=idle_kwh, idle_electricity_rub=idle_cost, fixed_rub=fixed,
        incremental_kwh_per_attempt=incremental_kwh_per_attempt,
        variable_rub_per_solved=variable, monthly_rub=monthly,
        full_rub_per_solved=monthly/load if monthly is not None else None,
        cost_at_capacity_rub=fixed+variable*capacity,
        comparisons=comparisons))


def fmt(value, digits=2):
    if value is None:
        return "н/д"
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def markdown(results, cfg, metrics):
    p=results["pilot_solved_tasks"]; a=results["apis"]; z=results["server"]; s=cfg["server"]
    own=s["model"]; cheapest=min(a,key=lambda k:a[k]["variable_rub_per_solved"])
    crossing=z["comparisons"][own]["theoretical_cross_solved"]
    # P95-length proxy: sum of per-token quantiles, not a local latency quantile.
    q_i=float(metrics[own]["quantiles"]["prompt_tokens"]["p95"])
    q_o=float(metrics[own]["quantiles"]["completion_tokens"]["p95"])
    t_long=q_i/s["prefill_tokens_per_s"]+q_o/s["decode_tokens_per_s"]+s["other_seconds_per_attempt"]
    def cross_text(x):
        return fmt(x,0) if x is not None else "нет при заданных наклонах"
    lines=[
        "# Экономика LLM-пайплайна", "",
        "Команда «Ошибка 404 IQ» · Чекпоинт 3 · дата расчёта: "+cfg["as_of"], "",
        "## 1. Единица расчёта и ожидаемая нагрузка", "",
        "В [первом чекпоинте](https://github.com/aith-llm-business/llm-business-dekabr-2026-oshibka-404-iq/pull/1) описан условный недельный сценарий питания на двух человек с бюджетом 5 000 ₽. "
        "Количественный прогноз пользователей в месяц не был задан. Поэтому для пилота используем явное проектное допущение, а не наблюдаемую статистику магазина.", "",
        f"- {cfg['pilot_households']} активных домохозяйств в месяц;",
        f"- {cfg['sessions_per_household']} сессии планирования на домохозяйство (приближённо еженедельно);",
        f"- {cfg['ingredient_tasks_per_session']} ингредиентов, требующих подбора или уточнения, на сессию;",
        f"- целевая нагрузка: **{fmt(p,0)} решённых задач в месяц** ({cfg['pilot_households']} × {cfg['sessions_per_household']} × {cfg['ingredient_tasks_per_session']}).", "",
        'Число домохозяйств выбрано как сценарный масштаб ограниченного пилота ИИ-ассистента для планирования питания и формирования продуктовой корзины, а не как прогноз фактической аудитории. Частота сессий соответствует приближённо еженедельному планированию. Количество ингредиентов отражает отдельные позиции, для которых требуется подобрать товар с учётом домашних запасов; это сценарное допущение, а не измеренный размер недельного меню.', "",
        'Произведение параметров задаёт целевой объём решённых задач Q, а не количество обращений к API. При доле успешных решений q ожидаемое число запусков составляет Q / q. Если же поступает Q запросов и каждый выполняется один раз, ожидаемое число решений составляет Q × q. Основное экономическое сравнение использует одинаковый целевой объём решённых задач для всех моделей.', "",
        "Одна задача — подбор или корректный ответ об отсутствии/необходимости уточнения по одному ингредиенту, а не целое недельное меню и не вся корзина. "
        "Доля решённых задач из замера используется для пересчёта числа попыток в число решений; в эксперименте не было автоматических повторов. "
        "Модель расходов оценивает эквивалентный объём всех попыток при таком же составе задач, а не обещает исправление каждой ошибки повторным вызовом. "
        "Реальную нагрузку и качество нужно перепроверить на пилоте.", "",
        "## 2. Стоимость работы по API", "",
        f"Весь экономический расчёт в RUB. Курс: 1 USD = {fmt(cfg['usd_to_rub'],4)} ₽ по [Банку России](https://www.cbr.ru/eng/currency_base/daily/?UniDbQuery.Posted=True&UniDbQuery.To=23.12.2026) на 23.12.2026. "
        "Затраты берутся из metrics.json; разбор тарифов, кэша, ошибок и пример расчёта по журналу — в [metrics.md](metrics.md). "
        "Claude — оценка по публичному тарифу, поскольку API не вернул фактическую стоимость; Nova и GPT-OSS — стоимость, сообщённая API, а не подтверждённая сумма списаний Disputa.", "",
        "Переменные затраты на решение = стоимость всех запусков (включая ошибки) / число решённых задач. "
        "Месячный бюджет = постоянные затраты + объём решённых задач × переменные затраты на решение. "
        "Полная стоимость решения = бюджет / объём. Для API фиксированный платёж принимаем равным нулю: расчёт on-demand, поиск по локальному CSV и нет платных внешних инструментов. "
        "Общие для всех вариантов расходы сайта, разработки, сопровождения каталога и интерфейса исключены из сравнения инкрементальных расходов компонента.", "",
        "| Модель | Запуски | Решено | Стоимость всех запусков, ₽ | Переменные ₽/решение | Ожидаемые попытки/мес. | Фикс., ₽/мес. | Полный бюджет, ₽/мес. | Полная ₽/решение |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,r in a.items():
        suffix=" (оценка)" if k=="claude-haiku-5-5" else ""
        lines.append(f"| {k}{suffix} | {r['n']} | {r['solved']} | {fmt(r['cost_set_rub'],6)} | {fmt(r['variable_rub_per_solved'],6)} | {fmt(r['attempts_expected'],0)} | {fmt(r['fixed_rub'])} | {fmt(r['monthly_rub'])} | {fmt(r['full_rub_per_solved'],6)} |")
    lines.extend(["", "## 3. Собственный сервер: та же открытая модель", "",
        "**Модель:** [OpenAI gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b), [карта модели](https://openai.com/index/gpt-oss-model-card/), [лицензия Apache 2.0](https://huggingface.co/openai/gpt-oss-20b/blob/main/LICENSE) с учётом политики использования gpt-oss. "
        "20,9 млрд параметров в MoE; допускается локальное использование. Формат для запуска: [GGUF MXFP4](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF), около 12,1 GB (11,27 GiB). "
        "Предлагаемый стек — Linux, CUDA, llama.cpp с поддержкой Harmony, один активный запрос, контекст 4096 токенов, max_tokens=1000; те же тесты, промпт и проверка результата. Реплики и серверная эксплуатация не запускались.", "",
        "**Конфигурация:** Ryzen 5 5600, RTX 5060 Ti 16 GB, RAM 32 GB DDR4, SSD 1 TB, "
        f"{fmt(s['purchase_rub'],0)} ₽ за один блок с НДС по [КВАНТ ПК, предложение для организаций](https://quantcomputers.ru/dlya-biznesa/katalog/5600-32-1000-5060ti16gb/); цена проверена {s['price_checked_at']}. "
        "По [официальной спецификации NVIDIA](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/) потребление видеокарты — 180 Вт, рекомендуемая мощность БП — 600 Вт; мощность БП не равна фактическому потреблению.", "",
        "Обоснование памяти: модель занимает около 11,27 GiB; консервативная верхняя оценка KV-кэша одного запроса в FP16 для 4096 токенов = 4096 × 24 слоя × 8 KV-голов × 64 × 2 (K и V) × 2 байта = 192 MiB (см. [конфигурацию модели](https://huggingface.co/openai/gpt-oss-20b/blob/main/original/config.json)). "
        "Остаётся около 4,5 GiB на CUDA, активации и рабочие буферы. Это оценка, а не замер VRAM конкретного сборщика; учитываем запас на формат сообщений. "
        "Официальное описание [gpt-oss](https://openai.com/index/introducing-gpt-oss/) указывает возможность запуска 20B на устройствах с 16 GB памяти. Совместимость и фактические пиковые расходы VRAM предстоит проверить.", "",
        "### Производительность и пропускная способность", "",
        "Публичный [тест llama.cpp на RTX 5060 Ti с GPT-OSS-20B MXFP4](https://qiita.com/garupon/items/3e67c0be1e2d8bfb1d67) (build 898acba6, без flash attention) даёт около 3471 ток/с для prefill 512, 2913 для prefill 2048 и 124 ток/с при генерации 128 токенов. "
        f"Для модели расходов снижаем скорости до {s['prefill_tokens_per_s']} входных и {s['decode_tokens_per_s']} выходных ток/с: длины наших ответов больше 128, окружение отличается, результат теста не является гарантией.", "",
        f"По журналу GPT-OSS средний вход = {fmt(z['mean_input_tokens'],2)}, средний выход = {fmt(z['mean_output_tokens'],2)} токена, включая reasoning; учтены все 36 запусков, в том числе неуспешные. "
        f"При одном вызове, отсутствии повторов и дополнительном времени {fmt(s['other_seconds_per_attempt'],2)} с на поиск, упаковку и локальную обработку:",
        "",
        f"t = {fmt(z['mean_input_tokens'],2)} / {s['prefill_tokens_per_s']} + {fmt(z['mean_output_tokens'],2)} / {s['decode_tokens_per_s']} + {fmt(s['other_seconds_per_attempt'],2)} = **{fmt(z['seconds_per_attempt'],3)} с/попытку**. "
        f"Если взять одновременно p95 входа ({fmt(q_i,2)}) и p95 выхода ({fmt(q_o,2)}), расчётное время обработки составит около {fmt(t_long,2)} с без очереди; это сценарий длинного запроса, не измеренный p95 задержки сервера.", "",
        f"Режим работы: {s['days_per_month']} × {s['hours_per_day']} = {fmt(z['hours'],0)} ч/мес.; пиковая интенсивность в {s['peak_factor']} раза выше средней, на пике загружаем один GPU не более чем на {fmt(s['max_peak_utilization']*100,0)}%. "
        f"Эффективный фонд вычислений: {fmt(z['effective_hours'],0)} ч/мес. Долю успешных задач принимаем как в API-тесте GPT-OSS ({metrics[own]['solved']}/{metrics[own]['n']}), "
        "поскольку локально тот же набор не прогонялся. Различия в runtime, токенизации и настройках способны изменить результат.", "",
        f"Оценка мощности = floor({fmt(z['effective_hours'],0)} × 3600 / {fmt(z['seconds_per_attempt'],3)} × {metrics[own]['solved']}/{metrics[own]['n']}) = **{fmt(z['capacity_solved'],0)} решённых задач/мес.** "
        "Это расчётный предел при выбранной модели пиков, не SLA; очередь, сетевые задержки, отказы и параллельность надо проверить нагрузочным тестом.", "",
        'Промежуточные расчёты выполняются без предварительного округления значений. Числа в тексте округлены для удобства представления. При расчёте предельной мощности итоговое количество задач округляется вниз до целого.', "",
        "### Постоянные и переменные расходы", "",
        f"Тариф электроэнергии: {fmt(s['electricity_rub_per_kwh'],2)} ₽/кВт·ч — ориентир категории НН за ноябрь 2026 г. по [сводке по Санкт-Петербургу](https://ess-energy.ru/tarify/sankt-peterburg); "
        "реальный договор юрлица может отличаться. Мощность всего блока — проектное допущение: "
        f"{fmt(s['idle_kw']*1000,0)} Вт в простое и {fmt(s['active_kw']*1000,0)} Вт при вычислениях. Электричество в простое относится к фиксированной части, при вычислениях добавляется только разница, чтобы не считать его дважды.", "",
        "| Постоянная статья | Расчёт | ₽/мес. |",
        "|---|---|---:|",
        f"| Амортизация | {fmt(s['purchase_rub'],0)} / {s['lifetime_months']} мес. | {fmt(z['amortization_rub'])} |",
        f"| Размещение, сеть, охлаждение | условная внутренняя аллокация (не коммерческое предложение) | {fmt(s['placement_rub_per_month'])} |",
        f"| Обслуживание | {s['maintenance_hours_per_month']} ч × {fmt(s['maintenance_rub_per_hour'],0)} ₽/ч, допущение | {fmt(z['maintenance_rub'])} |",
        f"| Электричество в простое | {fmt(z['idle_kwh'],2)} кВт·ч × {fmt(s['electricity_rub_per_kwh'],2)} | {fmt(z['idle_electricity_rub'])} |",
        f"| **Итого постоянные F** | | **{fmt(z['fixed_rub'])}** |", "",
        f"Переменная часть: (({fmt(s['active_kw'],2)} − {fmt(s['idle_kw'],2)}) × {fmt(z['seconds_per_attempt'],3)} / 3600 × {fmt(s['electricity_rub_per_kwh'],2)} + {fmt(s['external_rub_per_attempt'],2)}) / ({metrics[own]['solved']}/{metrics[own]['n']}) = **{fmt(z['variable_rub_per_solved'],6)} ₽/решение**. "
        "Внешний платный поиск и сервисы отсутствуют и в API, и при локальном запуске. Затраты на неуспешные попытки учитываются через деление на долю решений. "
        "Предполагаем существующее помещение, без резервного сервера, отдельного ИБП, стоимости капитала и остаточной стоимости; для промышленного SLA бюджет нужно расширить.", "",
        f"При пилотной нагрузке {fmt(p,0)} решённых задач/мес. собственный сервер требует **{fmt(z['monthly_rub'])} ₽/мес.** или {fmt(z['full_rub_per_solved'],6)} ₽ за решение (если нагрузка не выходит за предел мощности).", "",
        "## 4. Сравнение и график", "",
        "![Месячные расходы по API и на собственном сервере](economics.svg)", "",
        "Линии API: C(Q) = F_API + v_API × Q. Линия сервера: C_local(Q) = F_local + v_local × Q, только при Q ≤ пределу мощности.", "",
        f"Сравнение с тем же GPT-OSS-20B: теоретическая точка равенства (F_local − F_API) / (v_API − v_local) = {cross_text(crossing)} решённых задач/мес. "
        f"Она {'попадает' if z['comparisons'][own]['within_capacity'] else 'не попадает'} в область работы одной машины ({fmt(z['capacity_solved'],0)} задач/мес.). "
        f"На границе мощности GPT-OSS по API стоит {fmt(z['comparisons'][own]['api_at_capacity_rub'])} ₽/мес., сервер — {fmt(z['cost_at_capacity_rub'])} ₽/мес.", "",
        f"Самый дешёвый измеренный вариант API — {cheapest}: {fmt(a[cheapest]['variable_rub_per_solved'],6)} ₽/решение. "
        f"Его переменные затраты {'меньше' if a[cheapest]['variable_rub_per_solved']<z['variable_rub_per_solved'] else 'не меньше'} локальных; "
        f"точка равенства: {cross_text(z['comparisons'][cheapest]['theoretical_cross_solved'])}. "
        "При базовых допущениях экономии в пределах мощности нет, покупать сервер только ради удешевления этого компонента нецелесообразно.", "",
        "## 5. Решение для пилота", "",
        "По результатам основного эксперимента Claude Haiku решил 33/36 задач, Nova Micro — 30/36, GPT-OSS-20B — 24/36. "
        f"На выбранной пилотной нагрузке Claude стоит ориентировочно {fmt(a['claude-haiku-5-5']['monthly_rub'])} ₽/мес. против {fmt(a['amazon/nova-micro-v1']['monthly_rub'])} ₽/мес. у Nova, разница — {fmt(a['claude-haiku-5-5']['monthly_rub']-a['amazon/nova-micro-v1']['monthly_rub'])} ₽/мес. "
        "p95 времени полного запуска: Claude 2,56 с, Nova 1,50 с и GPT-OSS 7,79 с. При малом абсолютном ценовом разрыве рекомендуем для ограниченного пилота Claude по API: в нашем наборе больше корректных решений и приемлемое относительно остальных измеренное ожидание. "
        "Nova сохраняем как более быстрый и дешёвый альтернативный вариант; сравнение не доказывает превосходства на реальном трафике. "
        "На пилоте необходимо проверять ошибочные ответы, бюджет/ограничения и показывать результат пользователю для подтверждения. Не считать оценки производственной гарантией.", "",
        f"Пересмотреть архитектуру нужно при приближении к {fmt(z['capacity_solved'],0)} решённых задач/мес. (предел одной предложенной машины), резком изменении цен API или требований к обработке данных. "
        f"Теоретическая граница для той же GPT-OSS {cross_text(crossing)} недостижима на одной машине; при большей нагрузке необходимо заново оценить число серверов и пропускную способность. "
        "Перенос на собственное оборудование только из-за цены в текущих условиях не подтверждён.", "",
        "**Ограничения:** 36 учебных кейсов на модель, один прогон каждого, последовательная нагрузка; стоимость Claude оценочная, распределение провайдеров GPT-OSS может меняться. "
        "Локальный benchmark взят из публикации, а не измерен командой, перенос качества и состава токенов — допущение. Цены оборудования, электроэнергии и валюты относятся к дате расчёта или последнему доступному периоду. "
        "Экономика целого процесса меню и корзины не измерялась.", "",
        "## 6. Воспроизведение", "",
        "Из корня репозитория:", "", "```bash", "python3 checkpoint3/analyze.py", "python3 checkpoint3/economics.py", "```", "",
        "economics.py считывает metrics.json и economics_config.json, пересоздаёт этот отчёт, economics.json и economics.svg. "
        "Для изменения сценария измените pilot_households, sessions_per_household, ingredient_tasks_per_session или параметры сервера в economics_config.json. "
        "При изменении рыночных цен обновите ссылки и допущения; сценарные значения в отчёте не заменяют измерения. API-ключ и дополнительные библиотеки не нужны.", "",
        f"Источники приведены непосредственно в разделах; дата первоначальной проверки — 23.12.2026, цена оборудования повторно проверена {s['price_checked_at']}.", ""])
    return "\n".join(lines)


def graph(data, cfg):
    apis=data["apis"]; z=data["server"]; peak=z["capacity_solved"]; pilot=data["pilot_solved_tasks"]
    xmax=math.ceil(max(peak,pilot)*1.13/20000)*20000
    ymax=math.ceil(max(z["cost_at_capacity_rub"], *(r["fixed_rub"]+r["variable_rub_per_solved"]*xmax for r in apis.values()))*1.08/2000)*2000
    W,H=1120,680; x0,y0=120,475; pw,ph=930,330
    X=lambda n:x0+pw*n/xmax
    Y=lambda v:y0-ph*v/ymax
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">',
        '<title id="title">Сравнение месячных расходов API и собственного сервера</title>',
        '<desc id="desc">Число решённых задач в месяц по оси X, расходы в рублях по оси Y. Серверная линия ограничена мощностью.</desc>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#19273c">']
    def txt(x,y,t,size=14,anchor="start",fill="#19273c",weight="normal"):
        svg.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}" fill="{fill}" font-weight="{weight}">{escape(str(t))}</text>')
    def line(x1,y1,x2,y2,c,w=1,dash=""):
        svg.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{c}" stroke-width="{w}"'+(f' stroke-dasharray="{dash}"' if dash else '')+'/>')
    def dot(x,y,c):
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{c}" stroke="white" stroke-width="1.5"/>')
    txt(50,45,"Экономика подбора одного ингредиента",26,weight="bold")
    txt(50,73,"Расходы по журналу API и расчёт локальной GPT-OSS-20B · рубли в месяц",14,fill="#52647a")
    for idx,(model,r) in enumerate(apis.items()):
        xx=50+idx*265
        line(xx,110,xx+28,110,COLORS[idx],4); txt(xx+37,115,LABELS[model]+(" (оценка)" if model=="claude-haiku-5-5" else ""),13)
    line(845,110,873,110,COLORS[3],4); txt(883,115,"Свой сервер",13)
    txt(x0,135,"Расходы, ₽/мес.",13,fill="#52647a")
    for i in range(7):
        v=ymax*i/6
        line(x0,Y(v),x0+pw,Y(v),"#e2e8ef")
        txt(x0-14,Y(v)+5,fmt(v,0),12,"end","#52647a")
    for i in range(7):
        q=xmax*i/6
        line(X(q),y0,X(q),y0+6,"#8290a2")
        txt(X(q),y0+25,fmt(q/1000,0),12,"middle","#52647a")
    line(x0,y0,x0+pw,y0,"#8290a2",1.3);line(x0,y0,x0,y0-ph,"#8290a2",1.3)
    line(X(pilot),y0-ph,X(pilot),y0,"#75879d",1.5,"6 5")
    line(X(peak),y0-ph,X(peak),y0,"#a42c4a",1.5,"5 5")
    for idx,(m,r) in enumerate(apis.items()):
        cost=lambda q:r["fixed_rub"]+q*r["variable_rub_per_solved"]
        line(X(0),Y(cost(0)),X(xmax),Y(cost(xmax)),COLORS[idx],3)
        dot(X(pilot),Y(cost(pilot)),COLORS[idx])
    line(X(0),Y(z["fixed_rub"]),X(peak),Y(z["cost_at_capacity_rub"]),COLORS[3],4)
    dot(X(peak),Y(z["cost_at_capacity_rub"]),COLORS[3])
    if pilot<=peak: dot(X(pilot),Y(z["monthly_rub"]),COLORS[3])
    txt(X(peak)-10, Y(z["cost_at_capacity_rub"])-14,fmt(z["cost_at_capacity_rub"],0)+" ₽",14,"end",COLORS[3],weight="bold")
    txt(x0+pw/2,y0+53,"Решённые задачи в месяц, тыс.",15,"middle")
    # Notes clear of plotted points and tick labels.
    txt(50,570,"Пилот: "+fmt(pilot,0)+" задач/мес.  ·  Предел сервера: "+fmt(peak,0)+" задач/мес.",16,weight="bold")
    c=z["comparisons"][cfg["server"]["model"]]["theoretical_cross_solved"]
    txt(50,600,"Экстраполяция точки равенства с GPT-OSS по API: "+(fmt(c,0)+" задач/мес." if c is not None else "нет"),14)
    inside=any(r["within_capacity"] for r in z["comparisons"].values())
    txt(50,625,"Линия сервера обрывается на пределе мощности; "+("есть расчётное пересечение в допустимой области." if inside else "пересечений в допустимой области нет."),13,fill="#52647a")
    txt(50,650,f"Оценка на {cfg['as_of']} · открытая модель локально не запускалась · параметры и источники: economics.md",12,fill="#52647a")
    svg.append("</g></svg>")
    return "\n".join(svg)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics",type=Path,default=ROOT/"metrics.json")
    parser.add_argument("--config",type=Path,default=ROOT/"economics_config.json")
    parser.add_argument("--output-dir",type=Path,default=ROOT)
    args=parser.parse_args()
    metrics=read_json(args.metrics); cfg=read_json(args.config)
    results=compute(metrics,cfg)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/"economics.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (args.output_dir/"economics.md").write_text(markdown(results,cfg,metrics),encoding="utf-8")
    (args.output_dir/"economics.svg").write_text(graph(results,cfg),encoding="utf-8")
    print("Сценарная нагрузка:",results["pilot_solved_tasks"])
    for model, r in results["apis"].items():
        print(model, f"{r['monthly_rub']:.2f} RUB/мес.")
    local=results["server"]
    print("Свой сервер:",fmt(local["monthly_rub"]),"RUB/мес.")
    print("Предел мощности:",local["capacity_solved"])
    print("Отчёт, данные, график сохранены в",args.output_dir)


if __name__=="__main__":
    main()

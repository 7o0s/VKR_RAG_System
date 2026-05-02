"""Конвертер CSV-датасета в текстовый корпус для RAG-системы.

Читает data/raw/Result_84.csv, группирует по наименованию,
формирует текстовые фрагменты и сохраняет в data/corpus/corpus.json.

Запуск:
    python tools/csv_to_corpus.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

# Корень проекта — на уровень выше tools/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_CSV = PROJECT_ROOT / "data" / "raw" / "Result_84.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "corpus"
OUTPUT_FILE = OUTPUT_DIR / "corpus.json"

MAX_OFFERS_PER_ITEM = 15

# ── Колонки CSV ──────────────────────────────────────────────────
COL_NAME = "Наименование"
COL_UNIT = "Еденица измерения"
COL_PRICE_MAT = "Цена за материал"
COL_PRICE_WORK = "Цена за работу"
COL_ORG = "Организация"
COL_DATE = "Дата"


def load_csv(path: Path) -> pd.DataFrame:
    """Загрузить CSV и выполнить базовую предобработку."""
    print(f"Чтение {path} ...")
    df = pd.read_csv(path, sep="|")
    print(f"  Строк загружено: {len(df)}")

    # Убрать пробелы по краям в наименованиях
    df[COL_NAME] = df[COL_NAME].str.strip()

    # Парсинг дат
    df[COL_DATE] = pd.to_datetime(df[COL_DATE], utc=True)

    # Отфильтровать строки с отрицательными ценами
    neg_mask = (df[COL_PRICE_MAT] < 0) | (df[COL_PRICE_WORK] < 0)
    n_neg = neg_mask.sum()
    if n_neg > 0:
        print(f"  Пропущено строк с отрицательными ценами: {n_neg}")
        df = df[~neg_mask].copy()

    print(f"  Строк после фильтрации: {len(df)}")
    return df


def format_price_line(row: pd.Series) -> str:
    """Сформировать одну строку предложения поставщика."""
    org = row[COL_ORG]
    mat = row[COL_PRICE_MAT]
    work = row[COL_PRICE_WORK]
    date_str = row[COL_DATE].strftime("%d.%m.%Y")

    mat_part = "материал: нет" if mat == 0 else f"материал {mat:.2f} руб."
    work_part = "работа: нет" if work == 0 else f"работа {work:.2f} руб."

    return f"- {org}: {mat_part}, {work_part} ({date_str})"


def build_corpus(df: pd.DataFrame) -> list[dict]:
    """Сгруппировать строки по наименованию и сформировать корпус."""
    grouped = df.groupby(COL_NAME, sort=True)
    corpus: list[dict] = []
    item_num = 0

    for name, group in grouped:
        # Сортировка: сначала свежие
        group = group.sort_values(COL_DATE, ascending=False)

        # Ограничение до MAX_OFFERS_PER_ITEM записей
        group = group.head(MAX_OFFERS_PER_ITEM)

        unit = group[COL_UNIT].iloc[0]

        # Формируем текст
        lines = [
            f"Наименование: {name}",
            f"Единица измерения: {unit}",
            "",
            "Предложения поставщиков:",
        ]
        for _, row in group.iterrows():
            lines.append(format_price_line(row))

        text = "\n".join(lines)

        # Метаданные
        latest_date = group[COL_DATE].iloc[0].strftime("%d.%m.%Y")
        organizations = sorted(group[COL_ORG].unique().tolist())

        item_num += 1
        corpus.append({
            "id": f"item_{item_num:05d}",
            "text": text,
            "metadata": {
                "unit": unit,
                "num_offers": len(group),
                "latest_date": latest_date,
                "organizations": organizations,
            },
        })

    return corpus


def print_stats(corpus: list[dict]) -> None:
    """Вывести статистику по корпусу."""
    lengths = [len(item["text"]) for item in corpus]
    num_offers = [item["metadata"]["num_offers"] for item in corpus]

    print("\n" + "=" * 60)
    print("СТАТИСТИКА КОРПУСА")
    print("=" * 60)
    print(f"Всего фрагментов:        {len(corpus)}")
    print(f"Длина текста (символы):   min={min(lengths)}, max={max(lengths)}, "
          f"avg={sum(lengths) / len(lengths):.0f}")
    print(f"Предложений на товар:     min={min(num_offers)}, max={max(num_offers)}, "
          f"avg={sum(num_offers) / len(num_offers):.1f}")

    # Топ-10 самых длинных
    sorted_by_len = sorted(
        enumerate(corpus), key=lambda x: len(x[1]["text"]), reverse=True
    )
    print(f"\nТоп-10 самых длинных фрагментов:")
    for rank, (idx, item) in enumerate(sorted_by_len[:10], 1):
        name_short = item["text"].split("\n")[0].replace("Наименование: ", "")
        if len(name_short) > 70:
            name_short = name_short[:67] + "..."
        print(f"  {rank:2d}. [{item['id']}] {len(item['text']):5d} симв., "
              f"{item['metadata']['num_offers']:2d} предл. | {name_short}")


def print_examples(corpus: list[dict], n: int = 3) -> None:
    """Вывести примеры фрагментов."""
    print(f"\n{'=' * 60}")
    print(f"ПРИМЕРЫ ФРАГМЕНТОВ (первые {n})")
    print("=" * 60)
    for item in corpus[:n]:
        print(f"\n--- {item['id']} ---")
        print(item["text"])
        print(f"  metadata: {json.dumps(item['metadata'], ensure_ascii=False)}")


def main() -> None:
    if not INPUT_CSV.exists():
        print(f"ОШИБКА: файл не найден: {INPUT_CSV}", file=sys.stderr)
        sys.exit(1)

    df = load_csv(INPUT_CSV)
    corpus = build_corpus(df)

    # Сохранение
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nСохранение в {OUTPUT_FILE} ...")
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=2)
    print(f"  Записано {len(corpus)} фрагментов, "
          f"размер файла: {OUTPUT_FILE.stat().st_size / 1024 / 1024:.1f} МБ")

    print_stats(corpus)
    print_examples(corpus)


if __name__ == "__main__":
    main()

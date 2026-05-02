"""Форматирование ответа LLM в разные форматы вывода.

Поддерживаемые форматы:
- text: текстовый ответ (как есть от LLM)
- table: таблица pandas DataFrame для отображения в Streamlit
- estimate: структурированная смета с итогами
"""

import re
from dataclasses import dataclass, field
from enum import Enum

import pandas as pd

from app.core.logger import logger


class OutputFormat(Enum):
    """Доступные форматы вывода."""

    TEXT = "text"
    TABLE = "table"
    ESTIMATE = "estimate"


@dataclass
class EstimateLine:
    """Одна позиция сметы."""

    name: str
    unit: str
    quantity: float
    price_material: float
    price_work: float
    total: float


@dataclass
class FormattedOutput:
    """Результат форматирования."""

    format: OutputFormat
    raw_text: str
    table: pd.DataFrame | None = None
    estimate_lines: list[EstimateLine] = field(default_factory=list)
    estimate_total: float = 0.0


def format_as_text(raw_text: str) -> FormattedOutput:
    """Вернуть текст как есть."""
    return FormattedOutput(format=OutputFormat.TEXT, raw_text=raw_text)


def format_as_table(raw_text: str) -> FormattedOutput:
    """Извлечь табличные данные из текста LLM и построить DataFrame.

    Пытается распарсить markdown-таблицу или строки вида
    «Наименование | ед. | цена материала | цена работы».
    Если парсинг не удался — возвращает однострочную таблицу с текстом.
    """
    df = _parse_markdown_table(raw_text)

    if df is None:
        df = _parse_lines_to_table(raw_text)

    if df is None or df.empty:
        logger.info("Formatter: таблица не распознана, возврат текста")
        df = pd.DataFrame({"Ответ": [raw_text]})

    return FormattedOutput(format=OutputFormat.TABLE, raw_text=raw_text, table=df)


def format_as_estimate(raw_text: str) -> FormattedOutput:
    """Извлечь позиции сметы из текста LLM.

    Ищет строки с наименованием, единицей измерения и ценами.
    Формирует структурированную смету с итогами.
    """
    lines = _parse_estimate_lines(raw_text)

    total = sum(line.total for line in lines)

    table = None
    if lines:
        table = pd.DataFrame([
            {
                "№": i,
                "Наименование": line.name,
                "Ед. изм.": line.unit,
                "Кол-во": line.quantity,
                "Материал, руб.": line.price_material,
                "Работа, руб.": line.price_work,
                "Итого, руб.": line.total,
            }
            for i, line in enumerate(lines, 1)
        ])
        # Строка итого
        totals_row = pd.DataFrame([{
            "№": "",
            "Наименование": "ИТОГО",
            "Ед. изм.": "",
            "Кол-во": "",
            "Материал, руб.": table["Материал, руб."].sum(),
            "Работа, руб.": table["Работа, руб."].sum(),
            "Итого, руб.": total,
        }])
        table = pd.concat([table, totals_row], ignore_index=True)

    return FormattedOutput(
        format=OutputFormat.ESTIMATE,
        raw_text=raw_text,
        table=table,
        estimate_lines=lines,
        estimate_total=total,
    )


def format_output(raw_text: str, fmt: OutputFormat | str) -> FormattedOutput:
    """Форматировать ответ LLM в указанный формат.

    Args:
        raw_text: Текст ответа от LLM.
        fmt: Формат вывода (OutputFormat или строка "text"/"table"/"estimate").

    Returns:
        FormattedOutput с отформатированными данными.
    """
    if isinstance(fmt, str):
        fmt = OutputFormat(fmt)

    logger.info("Formatter: формат=%s, длина текста=%d", fmt.value, len(raw_text))

    match fmt:
        case OutputFormat.TEXT:
            return format_as_text(raw_text)
        case OutputFormat.TABLE:
            return format_as_table(raw_text)
        case OutputFormat.ESTIMATE:
            return format_as_estimate(raw_text)


# ── Парсеры ──────────────────────────────────────────────────────

def _parse_markdown_table(text: str) -> pd.DataFrame | None:
    """Попытаться извлечь markdown-таблицу из текста."""
    lines = text.strip().splitlines()

    # Ищем строки с |
    table_lines = [l for l in lines if "|" in l and l.strip().startswith("|")]
    if len(table_lines) < 3:  # заголовок + разделитель + хотя бы 1 строка
        return None

    # Парсим заголовки
    header_line = table_lines[0]
    headers = [h.strip() for h in header_line.strip("|").split("|")]

    # Пропускаем разделительную строку (---|---)
    data_lines = [
        l for l in table_lines[1:]
        if not re.fullmatch(r"[\s|:-]+", l)
    ]

    if not data_lines:
        return None

    rows: list[dict[str, str]] = []
    for line in data_lines:
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == len(headers):
            rows.append(dict(zip(headers, cells)))

    if not rows:
        return None

    df = pd.DataFrame(rows)
    df = _convert_numeric_columns(df)
    return df


def _parse_lines_to_table(text: str) -> pd.DataFrame | None:
    """Извлечь данные из нумерованного списка LLM.

    Ищет строки вида:
    1. Наименование — цена руб.
    - Наименование: цена руб.
    """
    pattern = re.compile(
        r"(?:^|\n)\s*(?:\d+[.)]\s*|[-•]\s*)"
        r"(.+?)"
        r"(?:\s*[-—:]\s*)"
        r"(\d[\d\s]*(?:[.,]\d+)?)\s*(?:руб|₽)",
        re.IGNORECASE,
    )

    matches = pattern.findall(text)
    if not matches:
        return None

    rows = []
    for name, price_str in matches:
        price_str = price_str.replace(" ", "").replace(",", ".")
        try:
            price = float(price_str)
        except ValueError:
            continue
        rows.append({"Наименование": name.strip(), "Цена, руб.": price})

    return pd.DataFrame(rows) if rows else None


def _parse_estimate_lines(text: str) -> list[EstimateLine]:
    """Извлечь позиции сметы из текста LLM.

    Ищет паттерны с наименованием, единицей, количеством и ценами.
    Поддерживает разные форматы вывода LLM.
    """
    lines: list[EstimateLine] = []

    # Паттерн для markdown-таблицы сметы
    # | № | Наименование | Ед. | Кол-во | Материал | Работа | Итого |
    row_pattern = re.compile(
        r"\|\s*\d+\s*\|"          # № п/п
        r"\s*(.+?)\s*\|"          # Наименование
        r"\s*(.+?)\s*\|"          # Ед. изм.
        r"\s*([\d.,]+)\s*\|"      # Кол-во
        r"\s*([\d.,\-]+)\s*\|"    # Цена материал
        r"\s*([\d.,\-]+)\s*\|"    # Цена работа
        r"\s*([\d.,\-]+)\s*\|?"   # Итого
    )

    for m in row_pattern.finditer(text):
        name = m.group(1).strip()
        unit = m.group(2).strip()

        # Пропускаем строку «ИТОГО» и заголовки-разделители
        if name.upper() in ("ИТОГО", "ВСЕГО", "---") or "---" in unit:
            continue

        qty = _parse_float(m.group(3))
        mat = _parse_float(m.group(4))
        work = _parse_float(m.group(5))
        total = _parse_float(m.group(6))

        # Если total не указан — считаем сами
        if total == 0 and (mat > 0 or work > 0):
            total = (mat + work) * qty

        lines.append(EstimateLine(
            name=name, unit=unit, quantity=qty,
            price_material=mat, price_work=work, total=total,
        ))

    if lines:
        return lines

    # Fallback: ищем построчно «наименование, ед., цена»
    simple_pattern = re.compile(
        r"(.+?)\s*,\s*"                             # наименование
        r"(шт|м пог|м\.?п\.?|м2|м3|кг|комплект|компл|л)\s*,?\s*"  # ед. изм.
        r"(?:материал\s*)?(\d[\d\s]*(?:[.,]\d+)?)\s*руб",  # цена
        re.IGNORECASE,
    )
    for m in simple_pattern.finditer(text):
        name = m.group(1).strip().lstrip("0123456789.-) ")
        unit = m.group(2).strip()
        price = _parse_float(m.group(3))
        lines.append(EstimateLine(
            name=name, unit=unit, quantity=1,
            price_material=price, price_work=0, total=price,
        ))

    return lines


def _parse_float(s: str) -> float:
    """Безопасный парсинг числа из строки."""
    s = s.strip().replace(" ", "").replace(",", ".").replace("—", "0").replace("-", "0")
    try:
        return round(float(s), 2)
    except ValueError:
        return 0.0


def _convert_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Попробовать сконвертировать строковые колонки в числовые."""
    for col in df.columns:
        try:
            converted = df[col].str.replace(",", ".", regex=False)
            converted = converted.str.replace(r"\s+", "", regex=True)
            df[col] = pd.to_numeric(converted)
        except (ValueError, TypeError, AttributeError):
            pass
    return df

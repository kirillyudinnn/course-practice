from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Iterable

from dotenv import load_dotenv
from mistralai.client import Mistral


DEFAULT_MODEL = "mistral-large-latest"

CATEGORY_ALIASES = {
    "театр": [
        "драмы",
        "комедии",
        "мюзиклы",
        "опера",
        "балет",
        "музыкальные",
        "хореография",
    ],
    "спектакль": [
        "драмы",
        "комедии",
        "мюзиклы",
        "опера",
        "балет",
        "музыкальные",
        "хореография",
    ],
    "концерт": [
        "инструментальная музыка",
        "классическая музыка",
        "поп-музыка",
        "рок",
        "джаз",
        "народная музыка",
        "эстрада",
    ],
    "музыка": [
        "инструментальная музыка",
        "классическая музыка",
        "поп-музыка",
        "рок",
        "джаз",
        "народная музыка",
        "эстрада",
    ],
    "экскурсия": [
        "пешеходные экскурсии",
        "речные экскурсии",
    ],
    "детям": [
        "детям от 3 до 6 лет",
        "детям от 7 до 11 лет",
        "от 3 до 6 лет",
        "от 7 до 11 лет",
    ],
}


@dataclass(frozen=True)
class ParsedQuery:
    date_from: date | None = None
    date_to: date | None = None
    time_from: time | None = None
    time_to: time | None = None
    max_price: float | None = None
    min_price: float | None = None
    categories: list[str] | None = None
    keywords: list[str] | None = None

    def category_terms(self) -> list[str]:
        return [term for term in self.categories or [] if term]

    def keyword_terms(self) -> list[str]:
        return [term for term in self.keywords or [] if term]


@dataclass(frozen=True)
class Event:
    item_id: str
    city: str
    category: str
    address: str
    name: str
    show_date: datetime
    price: float
    avg_price: float | None
    genres: str
    clean_description: str
    search_text: str


class QueryParseError(RuntimeError):
    pass


class MistralQueryParser:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        env_path: str | Path = ".env",
        api_key_env: str = "MISTRAL_API_KEY",
    ) -> None:
        load_dotenv(env_path)
        api_key = os.getenv(api_key_env) or os.getenv("API_KEY")
        if not api_key:
            raise QueryParseError(f"Environment variable {api_key_env} or API_KEY is not set.")

        self.model = model
        self.client = Mistral(api_key=api_key)

    def parse(self, user_query: str, reference_date: date) -> ParsedQuery:
        response = self.client.chat.complete(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": self._system_prompt(reference_date),
                },
                {
                    "role": "user",
                    "content": user_query,
                },
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = _message_content_to_text(response.choices[0].message.content)
        payload = _extract_json(content)
        return _parsed_query_from_payload(payload)

    @staticmethod
    def _system_prompt(reference_date: date) -> str:
        return f"""
Ты извлекаешь параметры поиска мероприятий из русского пользовательского запроса.
Сегодняшняя дата для относительных периодов: {reference_date.isoformat()}.
Неделя начинается в понедельник. Верни только валидный JSON без пояснений.

Схема JSON:
{{
  "date_from": "YYYY-MM-DD | null",
  "date_to": "YYYY-MM-DD | null",
  "time_from": "HH:MM | null",
  "time_to": "HH:MM | null",
  "max_price": "number | null",
  "min_price": "number | null",
  "categories": ["строки"],
  "keywords": ["строки"]
}}

Категории можно указывать как конкретные жанры из афиши или как широкие
намерения: театр, спектакль, концерт, музыка, экскурсия, детям.
Для имен авторов, праздников, произведений и тематик используй keywords.
Не извлекай город, адрес, метро, район или площадку и не добавляй их в keywords.
Если параметр не выражен явно, ставь null или пустой список.
""".strip()


class EventRepository:
    def __init__(self, csv_path: str | Path) -> None:
        self.csv_path = Path(csv_path)

    def load(self) -> list[Event]:
        events: list[Event] = []
        with self.csv_path.open(newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:
                event = self._event_from_row(row)
                if event is not None:
                    events.append(event)
        return events

    def _event_from_row(self, row: dict[str, str]) -> Event | None:
        show_date = _parse_datetime(row.get("show_date"))
        price = _parse_float(row.get("price"))
        if show_date is None or price is None:
            return None

        name = row.get("name") or ""
        category = row.get("category") or ""
        genres = row.get("genres") or ""
        clean_description = row.get("clean_description") or ""
        search_text = " ".join([name, category, genres, clean_description]).casefold()

        return Event(
            item_id=row.get("item_id") or "",
            city=row.get("city") or "",
            category=category,
            address=row.get("address") or "",
            name=name,
            show_date=show_date,
            price=price,
            avg_price=_parse_float(row.get("avg_price")),
            genres=genres,
            clean_description=clean_description,
            search_text=search_text,
        )


class EventFilter:
    def apply(self, events: Iterable[Event], query: ParsedQuery) -> list[Event]:
        return [event for event in events if self._matches(event, query)]

    def _matches(self, event: Event, query: ParsedQuery) -> bool:
        if query.date_from and event.show_date.date() < query.date_from:
            return False
        if query.date_to and event.show_date.date() > query.date_to:
            return False
        if query.time_from and event.show_date.time() < query.time_from:
            return False
        if query.time_to and event.show_date.time() > query.time_to:
            return False
        if query.min_price is not None and event.price < query.min_price:
            return False
        if query.max_price is not None and event.price > query.max_price:
            return False
        if query.category_terms() and not self._matches_any_category(event, query.category_terms()):
            return False
        if query.keyword_terms() and not self._matches_any_keyword(event, query.keyword_terms()):
            return False
        return True

    @staticmethod
    def _matches_any_category(event: Event, categories: list[str]) -> bool:
        event_terms = f"{event.category} {event.genres}".casefold()
        for category in categories:
            normalized = category.casefold()
            expanded = [normalized, *CATEGORY_ALIASES.get(normalized, [])]
            if any(term in event_terms for term in expanded):
                return True
        return False

    @staticmethod
    def _matches_any_keyword(event: Event, keywords: list[str]) -> bool:
        return any(keyword.casefold() in event.search_text for keyword in keywords)


class DummyRanker:
    def rank(self, query: ParsedQuery, events: Iterable[Event]) -> list[Event]:
        # TODO: replace with TF-IDF, embeddings, or weighted scoring.
        return sorted(events, key=lambda event: event.show_date)


class EventSearchService:
    def __init__(
        self,
        csv_path: str | Path,
        parser: MistralQueryParser,
        event_filter: EventFilter | None = None,
        ranker: DummyRanker | None = None,
    ) -> None:
        self.repository = EventRepository(csv_path)
        self.parser = parser
        self.event_filter = event_filter or EventFilter()
        self.ranker = ranker or DummyRanker()

    def search(
        self,
        user_query: str,
        limit: int = 10,
        city: str | None = None,
        reference_date: date | None = None,
    ) -> list[Event]:
        if reference_date is None:
            raise QueryParseError("Reference date is required.")
        parsed_query = self.parser.parse(user_query, reference_date=reference_date)
        events = self.repository.load()
        if city:
            events = [event for event in events if event.city.casefold() == city.casefold()]
        filtered_events = self.event_filter.apply(events, parsed_query)
        ranked_events = self.ranker.rank(parsed_query, filtered_events)
        return ranked_events[:limit]


def format_event(event: Event) -> str:
    return (
        f"{event.name}\n"
        f"  Дата: {event.show_date:%Y-%m-%d %H:%M}\n"
        f"  Город: {event.city}\n"
        f"  Категория: {event.category or 'не указана'}\n"
        f"  Цена: {event.price:g} руб.\n"
        f"  Адрес: {event.address}"
    )


def _parsed_query_from_payload(payload: dict[str, Any]) -> ParsedQuery:
    return ParsedQuery(
        date_from=_parse_date(payload.get("date_from")),
        date_to=_parse_date(payload.get("date_to")),
        time_from=_parse_time(payload.get("time_from")),
        time_to=_parse_time(payload.get("time_to")),
        max_price=_parse_float(payload.get("max_price")),
        min_price=_parse_float(payload.get("min_price")),
        categories=_string_list(payload.get("categories")),
        keywords=_string_list(payload.get("keywords")),
    )


def _extract_json(content: str) -> dict[str, Any]:
    stripped = content.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)

    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise QueryParseError(f"Mistral returned invalid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise QueryParseError("Mistral returned JSON that is not an object.")
    return payload


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif hasattr(item, "text"):
                parts.append(str(item.text))
        return "".join(parts)
    return str(content)


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.casefold() == "null":
        return None
    return text


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _parse_date(value: Any) -> date | None:
    text = _optional_str(value)
    if text is None:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise QueryParseError(f"Invalid date value: {text}") from exc


def _parse_time(value: Any) -> time | None:
    text = _optional_str(value)
    if text is None:
        return None
    try:
        return time.fromisoformat(text)
    except ValueError as exc:
        raise QueryParseError(f"Invalid time value: {text}") from exc


def _parse_datetime(value: Any) -> datetime | None:
    text = _optional_str(value)
    if text is None:
        return None
    try:
        return datetime.fromisoformat(text.removesuffix(".0"))
    except ValueError:
        return None


def _parse_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

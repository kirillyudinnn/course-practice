from __future__ import annotations

from datetime import date
from html import escape
from pathlib import Path

import streamlit as st

from event_search import DEFAULT_MODEL, Event, EventSearchService, MistralQueryParser, QueryParseError


DEFAULT_CSV_PATH = "ticketland_events_info.csv"
CARDS_PER_ROW = 3
CITY_OPTIONS = ["Москва", "Санкт-Петербург"]
DEFAULT_REFERENCE_DATE = date(2026, 6, 5)


def main() -> None:
    st.set_page_config(page_title="Ticketland Event Search", layout="wide")
    _render_styles()
    st.title("Поиск мероприятий")
    st.caption("Введите запрос на русском языке. Новый поиск заменяет текущую выдачу.")

    _init_session_state()
    _render_search_form()
    _render_results()


def _init_session_state() -> None:
    st.session_state.setdefault("last_query", "")
    st.session_state.setdefault("last_city", CITY_OPTIONS[0])
    st.session_state.setdefault("last_reference_date", DEFAULT_REFERENCE_DATE)
    st.session_state.setdefault("results", [])
    st.session_state.setdefault("error", None)


def _render_search_form() -> None:
    with st.sidebar:
        st.header("Настройки")
        city = st.selectbox("Город", CITY_OPTIONS)
        reference_date = st.date_input("Дата отсчета", value=DEFAULT_REFERENCE_DATE)
        limit = st.number_input("Количество результатов", min_value=1, max_value=50, value=12)
        csv_path = st.text_input("CSV файл", value=DEFAULT_CSV_PATH)
        model = st.text_input("Mistral model", value=DEFAULT_MODEL)
        env_path = st.text_input(".env файл", value=".env")

    with st.form("event_search_form"):
        query = st.text_area(
            "Ваш запрос",
            placeholder="Например: Найди спектакли на июнь до 5000 рублей",
            height=90,
        )
        submitted = st.form_submit_button("Найти")

    if not submitted:
        return

    cleaned_query = query.strip()
    if not cleaned_query:
        st.session_state.results = []
        st.session_state.error = "Введите поисковый запрос."
        st.session_state.last_query = ""
        st.session_state.last_city = city
        st.session_state.last_reference_date = reference_date
        return

    st.session_state.last_query = cleaned_query
    st.session_state.last_city = city
    st.session_state.last_reference_date = reference_date
    st.session_state.results = []
    st.session_state.error = None

    with st.spinner("Ищу подходящие мероприятия..."):
        try:
            parser = MistralQueryParser(model=model, env_path=env_path)
            service = EventSearchService(csv_path=Path(csv_path), parser=parser)
            st.session_state.results = service.search(
                cleaned_query,
                limit=int(limit),
                city=city,
                reference_date=reference_date,
            )
        except QueryParseError as exc:
            st.session_state.error = str(exc)
        except Exception as exc:
            st.session_state.error = f"Не удалось выполнить поиск: {exc}"


def _render_results() -> None:
    if st.session_state.error:
        st.error(st.session_state.error)
        return

    results: list[Event] = st.session_state.results
    if not st.session_state.last_query:
        st.info("Задайте первый запрос, чтобы увидеть подборку мероприятий.")
        return

    st.subheader(f"Результаты по запросу: {st.session_state.last_query}")
    st.caption(f"Город: {st.session_state.last_city}")
    st.caption(f"Дата отсчета: {st.session_state.last_reference_date:%Y-%m-%d}")

    if not results:
        st.warning("По вашему запросу ничего не найдено.")
        return

    st.write(f"Найдено мероприятий: {len(results)}")
    for start in range(0, len(results), CARDS_PER_ROW):
        columns = st.columns(CARDS_PER_ROW)
        for column, event in zip(columns, results[start : start + CARDS_PER_ROW]):
            with column:
                _render_event_card(event)


def _render_event_card(event: Event) -> None:
    st.markdown(
        f"""
        <div class="event-card">
            <h4>{escape(event.name or "Без названия")}</h4>
            <p><strong>Дата:</strong> {event.show_date:%Y-%m-%d %H:%M}</p>
            <p><strong>Категория:</strong> {escape(event.category or "не указана")}</p>
            <p><strong>Цена:</strong> {event.price:g} руб.</p>
            <p><strong>Адрес:</strong> {escape(event.address or "не указан")}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_styles() -> None:
    st.markdown(
        """
        <style>
        .event-card {
            border: 1px solid rgba(128, 128, 128, 0.35);
            border-radius: 12px;
            padding: 16px;
            margin-bottom: 16px;
            min-height: 260px;
            background: rgba(128, 128, 128, 0.06);
        }
        .event-card h4 {
            margin-top: 0;
            margin-bottom: 12px;
        }
        .event-card p {
            margin: 6px 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

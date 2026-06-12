from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from event_search import (
    DEFAULT_MODEL,
    EventSearchService,
    MistralQueryParser,
    QueryParseError,
    format_event,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Search Ticketland events with Mistral query parsing.")
    parser.add_argument("query", help="Natural language search query.")
    parser.add_argument("--limit", type=int, default=10, help="Maximum number of events to show.")
    parser.add_argument(
        "--csv",
        default="ticketland_events_info.csv",
        help="Path to Ticketland events CSV file.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Mistral model name.")
    parser.add_argument("--env", default=".env", help="Path to .env file with MISTRAL_API_KEY.")
    parser.add_argument(
        "--reference-date",
        required=True,
        help="Reference date for relative phrases, in YYYY-MM-DD format.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        reference_date = date.fromisoformat(args.reference_date)
        parser = MistralQueryParser(model=args.model, env_path=args.env)
        service = EventSearchService(csv_path=Path(args.csv), parser=parser)
        events = service.search(args.query, limit=args.limit, reference_date=reference_date)
    except (QueryParseError, ValueError) as exc:
        print(f"Could not parse query: {exc}")
        return 2

    if not events:
        print("No events found.")
        return 0

    for index, event in enumerate(events, start=1):
        print(f"{index}. {format_event(event)}")
        if index != len(events):
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

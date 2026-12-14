"""Adapters mapping public real/realistic transaction datasets into the 7-table Swiss schema."""

from hackathon.adapters.public_mapper import (
    SPARKOV_TO_MCC,
    UCI_DEFAULT_URL,
    fetch_uci_csv,
    map_uci_credit_card,
)

__all__ = [
    "SPARKOV_TO_MCC",
    "UCI_DEFAULT_URL",
    "fetch_uci_csv",
    "map_uci_credit_card",
]

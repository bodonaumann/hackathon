"""Adapters mapping public real/realistic transaction datasets into the 7-table Swiss schema."""

from hackathon.adapters.ibm_mapper import map_ibm_aml, map_ibm_credit_card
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
    "map_ibm_aml",
    "map_ibm_credit_card",
    "map_uci_credit_card",
]

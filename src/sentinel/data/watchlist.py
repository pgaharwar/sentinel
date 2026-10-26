"""The companies Sentinel covers, with their SEC identifiers (CIK)."""

from __future__ import annotations

from dataclasses import dataclass

from sentinel.data.http import DataSourceError


@dataclass(frozen=True)
class Company:
    ticker: str
    name: str
    cik: int  # SEC Central Index Key


WATCHLIST: dict[str, Company] = {
    c.ticker: c
    for c in [
        Company("META", "Meta Platforms", 1326801),
        Company("GOOGL", "Alphabet", 1652044),
        Company("NVDA", "NVIDIA", 1045810),
        Company("TSLA", "Tesla", 1318605),
        Company("SPCX", "SpaceX (Space Exploration Technologies)", 1181412),
        Company("MU", "Micron Technology", 723125),
        Company("AMD", "Advanced Micro Devices", 2488),
        Company("AMAT", "Applied Materials", 6951),
    ]
}

# Other tickers people use for the same company.
ALIASES = {"GOOG": "GOOGL", "FB": "META"}


def resolve(ticker: str) -> Company:
    """Look up a watchlist company by ticker ("nvda", "$NVDA" and "GOOG" all work)."""
    symbol = ticker.strip().upper().lstrip("$")
    symbol = ALIASES.get(symbol, symbol)
    company = WATCHLIST.get(symbol)
    if company is None:
        covered = ", ".join(WATCHLIST)
        raise DataSourceError(f"{ticker!r} is not on the watchlist. Covered tickers: {covered}")
    return company


def watchlist_text() -> str:
    """One line per company, for the system prompt."""
    return "\n".join(f"- {c.ticker}: {c.name}" for c in WATCHLIST.values())

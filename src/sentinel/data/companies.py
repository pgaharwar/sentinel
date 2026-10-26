"""Companies: ticker clean-up and the `Company` record.

Any company registered with the SEC can be looked up (see `edgar.lookup_company`, which finds
its CIK in the SEC's ticker file). The *coverage* list in settings is separate: it names the
companies Sentinel follows closely, whose filings get indexed for search.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from sentinel.data.http import DataSourceError

# Letters and digits, optionally a share class: "NVDA", "BRK.B". At most 10 characters.
TICKER_PATTERN = re.compile(r"^[A-Z][A-Z0-9]{0,6}(\.[A-Z0-9]{1,2})?$")


@dataclass(frozen=True)
class Company:
    ticker: str
    name: str
    cik: int  # SEC Central Index Key


def normalize_ticker(ticker: str) -> str:
    """'nvda', '$NVDA' -> 'NVDA'; 'brk-b' -> 'BRK.B'. Raises DataSourceError for non-tickers."""
    symbol = ticker.strip().upper().lstrip("$").replace("-", ".")
    if not TICKER_PATTERN.match(symbol):
        raise DataSourceError(f"{ticker!r} doesn't look like a stock ticker")
    return symbol

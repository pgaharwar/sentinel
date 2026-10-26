"""Data sources: the HTTP helper, tickers, EDGAR parsing and Finnhub, all offline."""

from __future__ import annotations

import time

import httpx
import pytest

from fakes import Outcomes, mock_transport
from sentinel.config import get_settings
from sentinel.data import edgar, finnhub, http
from sentinel.data.companies import Company, normalize_ticker
from sentinel.data.http import DataSourceError, MinInterval, TTLCache, get_json

NVDA = Company("NVDA", "NVIDIA CORP", 1045810)

# The SEC ticker file's real shape (abridged).
SEC_TICKERS = {
    "0": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"},
    "1": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
    "2": {"cik_str": 1067983, "ticker": "BRK-B", "title": "BERKSHIRE HATHAWAY INC"},
    "3": {"cik_str": 1181412, "ticker": "SPCX", "title": "Space Exploration Technologies Corp"},
}


def fact(start: str | None, end: str, val: float, form: str, filed: str, accn: str) -> dict:
    f = {"end": end, "val": val, "form": form, "filed": filed, "accn": accn}
    if start:
        f["start"] = start
    return f


# A company-facts document with the real structure and its real pitfalls: comparatives
# repeated in later filings (one restated), year-to-date 10-Q periods, and revenue moving from
# one XBRL concept to another between years.
COMPANY_FACTS = {
    "cik": 1045810,
    "entityName": "NVIDIA CORP",
    "facts": {
        "us-gaap": {
            "Revenues": {
                "units": {
                    "USD": [
                        fact(
                            "2024-01-29",
                            "2025-01-26",
                            130.5e9,
                            "10-K",
                            "2025-02-26",
                            "0001045810-25-000023",
                        ),
                        # FY2024 as first reported, then restated in the FY2025 10-K.
                        fact(
                            "2023-01-30",
                            "2024-01-28",
                            60.9e9,
                            "10-K",
                            "2024-02-21",
                            "0001045810-24-000029",
                        ),
                        fact(
                            "2023-01-30",
                            "2024-01-28",
                            60.922e9,
                            "10-K",
                            "2025-02-26",
                            "0001045810-25-000023",
                        ),
                        # A quarter, and the six-month year-to-date figure from the same 10-Q.
                        fact(
                            "2025-04-28",
                            "2025-07-27",
                            46.7e9,
                            "10-Q",
                            "2025-08-27",
                            "0001045810-25-000209",
                        ),
                        fact(
                            "2025-01-27",
                            "2025-07-27",
                            90.8e9,
                            "10-Q",
                            "2025-08-27",
                            "0001045810-25-000209",
                        ),
                        fact(
                            "2025-01-27",
                            "2025-04-27",
                            44.1e9,
                            "10-Q",
                            "2025-05-28",
                            "0001045810-25-000116",
                        ),
                    ]
                }
            },
            # Older years used a different revenue concept.
            "SalesRevenueNet": {
                "units": {
                    "USD": [
                        fact(
                            "2022-01-31",
                            "2023-01-29",
                            26.97e9,
                            "10-K",
                            "2023-02-24",
                            "0001045810-23-000017",
                        ),
                    ]
                }
            },
            "NetIncomeLoss": {
                "units": {
                    "USD": [
                        fact(
                            "2024-01-29",
                            "2025-01-26",
                            72.88e9,
                            "10-K",
                            "2025-02-26",
                            "0001045810-25-000023",
                        ),
                        fact(
                            "2025-04-28",
                            "2025-07-27",
                            26.42e9,
                            "10-Q",
                            "2025-08-27",
                            "0001045810-25-000209",
                        ),
                    ]
                }
            },
            "EarningsPerShareDiluted": {
                "units": {
                    "USD/shares": [
                        fact(
                            "2024-01-29",
                            "2025-01-26",
                            2.94,
                            "10-K",
                            "2025-02-26",
                            "0001045810-25-000023",
                        ),
                    ]
                }
            },
            "CashAndCashEquivalentsAtCarryingValue": {
                "units": {
                    "USD": [
                        fact(
                            None,
                            "2025-01-26",
                            8.589e9,
                            "10-K",
                            "2025-02-26",
                            "0001045810-25-000023",
                        ),
                        fact(
                            None,
                            "2025-07-27",
                            11.64e9,
                            "10-Q",
                            "2025-08-27",
                            "0001045810-25-000209",
                        ),
                    ]
                }
            },
        }
    },
}

SUBMISSIONS = {
    "cik": "1045810",
    "filings": {
        "recent": {
            "accessionNumber": [
                "0001045810-25-000209",
                "0001045810-25-000200",
                "0001045810-25-000023",
            ],
            "filingDate": ["2025-08-27", "2025-08-27", "2025-02-26"],
            "reportDate": ["2025-07-27", "", "2025-01-26"],
            "form": ["10-Q", "8-K", "10-K"],
            "primaryDocument": ["nvda-20250727.htm", "nvda-8k.htm", "nvda-20250126.htm"],
            # Real documents sometimes have a shorter column; parsing must not drop rows.
            "primaryDocDescription": ["10-Q"],
        }
    },
}


# --- the HTTP helper ---------------------------------------------------------------------


async def test_get_json_retries_transient_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[httpx.Request] = []
    routes = {"/x": Outcomes([503, httpx.ConnectTimeout("slow"), {"ok": True}])}
    monkeypatch.setattr(http, "transport", mock_transport(routes, sent))
    assert await get_json("https://example.test/x", source="Test") == {"ok": True}
    assert len(sent) == 3


async def test_get_json_gives_up_with_a_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(http, "transport", mock_transport({"/x": Outcomes([503, 503, 503])}))
    with pytest.raises(DataSourceError, match="Test is unavailable right now \\(HTTP 503\\)"):
        await get_json("https://example.test/x", source="Test")


@pytest.mark.parametrize(
    ("status", "message"), [(404, "no data"), (403, "refused"), (400, "HTTP 400")]
)
async def test_get_json_does_not_retry_client_errors(
    monkeypatch: pytest.MonkeyPatch, status: int, message: str
) -> None:
    sent: list[httpx.Request] = []
    monkeypatch.setattr(http, "transport", mock_transport({"/x": status}, sent))
    with pytest.raises(DataSourceError, match=message):
        await get_json("https://example.test/x", source="Test")
    assert len(sent) == 1


async def test_ttl_cache_hits_expires_and_never_caches_errors() -> None:
    cache = TTLCache()
    calls = 0

    async def fetch() -> int:
        nonlocal calls
        calls += 1
        return calls

    assert await cache.get_or_fetch("k", 60, fetch) == 1
    assert await cache.get_or_fetch("k", 60, fetch) == 1  # cached
    assert await cache.get_or_fetch("short", 0, fetch) == 2
    assert await cache.get_or_fetch("short", 0, fetch) == 3  # expired immediately

    async def fail() -> int:
        raise DataSourceError("down")

    with pytest.raises(DataSourceError):
        await cache.get_or_fetch("bad", 60, fail)
    assert await cache.get_or_fetch("bad", 60, fetch) == 4  # the failure was not cached


async def test_min_interval_spaces_out_calls() -> None:
    gap = MinInterval(0.05)
    started = time.monotonic()
    for _ in range(3):
        await gap.wait()
    assert time.monotonic() - started >= 0.09  # 3 calls -> at least 2 gaps


# --- tickers -------------------------------------------------------------------------------


def test_normalize_ticker() -> None:
    assert normalize_ticker(" nvda ") == "NVDA"
    assert normalize_ticker("$AMD") == "AMD"
    assert normalize_ticker("brk-b") == "BRK.B"
    for bad in ("", "Apple Inc", "NVDA; DROP", "TOOLONGTICKER"):
        with pytest.raises(DataSourceError, match="doesn't look like a stock ticker"):
            normalize_ticker(bad)


async def test_lookup_company_uses_the_sec_ticker_file(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[httpx.Request] = []
    monkeypatch.setattr(
        http, "transport", mock_transport({"/files/company_tickers.json": SEC_TICKERS}, sent)
    )
    settings = get_settings()
    assert await edgar.lookup_company("AAPL", settings) == Company("AAPL", "Apple Inc.", 320193)
    assert (await edgar.lookup_company("BRK.B", settings)).cik == 1067983
    assert (await edgar.lookup_company("SPCX", settings)).cik == 1181412
    with pytest.raises(DataSourceError, match="ZZZZ is not in the SEC's list"):
        await edgar.lookup_company("ZZZZ", settings)
    assert len(sent) == 1  # one download serves every lookup for a day
    assert sent[0].url.host == "www.sec.gov"
    assert sent[0].headers["User-Agent"] == "Sentinel tests tests@example.com"


async def test_an_empty_ticker_file_is_an_error_not_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    routes = {"/files/company_tickers.json": Outcomes([{}, SEC_TICKERS])}
    monkeypatch.setattr(http, "transport", mock_transport(routes))
    with pytest.raises(DataSourceError, match="empty ticker list"):
        await edgar.lookup_company("NVDA", get_settings())
    assert (await edgar.lookup_company("NVDA", get_settings())).cik == 1045810


# --- EDGAR parsing -------------------------------------------------------------------------


def test_annual_figures_pick_latest_filing_and_fall_back_to_older_concepts() -> None:
    rows = edgar.extract_financials(COMPANY_FACTS, NVDA.cik, "annual")
    assert [r["period_end"] for r in rows] == ["2025-01-26", "2024-01-28", "2023-01-29"]
    latest = rows[0]
    assert latest["revenue"] == "$130.50B"
    assert latest["net_income"] == "$72.88B"
    assert latest["eps_diluted"] == "$2.94"
    assert latest["cash_and_equivalents"] == "$8.59B"
    assert latest["gross_profit"] is None  # not in this document
    assert latest["source"] == (
        "https://www.sec.gov/Archives/edgar/data/1045810/000104581025000023/"
        "0001045810-25-000023-index.htm"
    )
    assert rows[1]["revenue"] == "$60.92B"  # the restated value, not the first report
    assert rows[2]["revenue"] == "$26.97B"  # from SalesRevenueNet


def test_quarterly_figures_skip_year_to_date_periods() -> None:
    rows = edgar.extract_financials(COMPANY_FACTS, NVDA.cik, "quarterly")
    assert [(r["period_start"], r["period_end"]) for r in rows] == [
        ("2025-04-28", "2025-07-27"),
        ("2025-01-27", "2025-04-27"),
    ]
    assert rows[0]["revenue"] == "$46.70B"  # not the $90.8B six-month figure
    assert rows[0]["cash_and_equivalents"] == "$11.64B"
    assert rows[1]["net_income"] is None


def test_parse_filings_handles_short_columns() -> None:
    filings = edgar.parse_filings(SUBMISSIONS, NVDA.cik)
    assert len(filings) == 3
    assert filings[0] == {
        "form": "10-Q",
        "filed": "2025-08-27",
        "period": "2025-07-27",
        "description": "10-Q",
        "url": "https://www.sec.gov/Archives/edgar/data/1045810/000104581025000209/nvda-20250727.htm",
    }
    assert filings[1]["period"] is None and filings[1]["description"] is None


async def test_edgar_sends_user_agent_and_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[httpx.Request] = []
    routes = {"/api/xbrl/companyfacts/CIK0001045810.json": COMPANY_FACTS}
    monkeypatch.setattr(http, "transport", mock_transport(routes, sent))
    settings = get_settings()
    first = await edgar.financials(NVDA, "annual", 2, settings)
    again = await edgar.financials(NVDA, "quarterly", 1, settings)
    assert len(first) == 2 and len(again) == 1
    assert len(sent) == 1  # both periods come from one cached download
    assert sent[0].headers["User-Agent"] == "Sentinel tests tests@example.com"


async def test_edgar_requires_a_user_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTINEL_SEC_USER_AGENT", "")
    get_settings.cache_clear()
    with pytest.raises(DataSourceError, match="SENTINEL_SEC_USER_AGENT"):
        await edgar.financials(NVDA, "annual", 4, get_settings())


async def test_recent_filings_filters_forms_and_amendments(monkeypatch: pytest.MonkeyPatch) -> None:
    subs = {
        "filings": {
            "recent": {**SUBMISSIONS["filings"]["recent"], "form": ["10-Q", "8-K", "10-K/A"]}
        }
    }
    monkeypatch.setattr(
        http, "transport", mock_transport({"/submissions/CIK0001045810.json": subs})
    )
    filings = await edgar.recent_filings(NVDA, ["10-k"], 5, get_settings())
    assert [f["form"] for f in filings] == ["10-K/A"]
    with pytest.raises(DataSourceError, match="No recent 20-F filings"):
        await edgar.recent_filings(NVDA, ["20-F"], 5, get_settings())


# --- Finnhub -------------------------------------------------------------------------------


async def test_quote_uses_a_header_not_the_url(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[httpx.Request] = []
    q = {
        "c": 190.5,
        "d": 2.1,
        "dp": 1.11,
        "h": 191.0,
        "l": 187.2,
        "o": 188.0,
        "pc": 188.4,
        "t": 1761336000,
    }
    monkeypatch.setattr(http, "transport", mock_transport({"/api/v1/quote": q}, sent))
    result = await finnhub.quote("NVDA", get_settings())
    assert result["price"] == 190.5
    assert result["as_of"] == "2025-10-24T20:00+00:00"
    assert sent[0].headers["X-Finnhub-Token"] == "test-finnhub-key"
    assert "token" not in str(sent[0].url)


async def test_unknown_symbol_zeros_mean_no_quote(monkeypatch: pytest.MonkeyPatch) -> None:
    zeros = {"c": 0, "d": None, "dp": None, "h": 0, "l": 0, "o": 0, "pc": 0, "t": 0}
    monkeypatch.setattr(
        http, "transport", mock_transport({"/api/v1/quote": zeros, "/api/v1/stock/profile2": {}})
    )
    with pytest.raises(DataSourceError, match="no quote"):
        await finnhub.quote("NVDA", get_settings())
    with pytest.raises(DataSourceError, match="no profile"):
        await finnhub.profile("NVDA", get_settings())


async def test_profile_formats_market_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    p = {
        "name": "NVIDIA Corp",
        "exchange": "NASDAQ",
        "finnhubIndustry": "Semiconductors",
        "marketCapitalization": 4630000.5,
        "shareOutstanding": 24300.25,
        "ipo": "1999-01-22",
        "weburl": "https://www.nvidia.com/",
    }
    monkeypatch.setattr(http, "transport", mock_transport({"/api/v1/stock/profile2": p}))
    result = await finnhub.profile("NVDA", get_settings())
    assert result["market_cap"] == "$4.63T"
    assert result["shares_outstanding_millions"] == 24300.2


async def test_finnhub_requires_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FINNHUB_API_KEY", " ")
    with pytest.raises(DataSourceError, match="FINNHUB_API_KEY"):
        await finnhub.quote("NVDA", get_settings())

"""SEC EDGAR: key financial figures (from XBRL "company facts") and recent filings.

API docs: https://www.sec.gov/edgar/sec-api-documentation. No key is needed, but every request
must send a User-Agent with a name and email, and stay under 10 requests a second.

Company facts are messy in three ways this module handles:
1. The same figure is reported under different XBRL concepts over the years (for example
   revenue as `Revenues` or `RevenueFromContractWithCustomerExcludingAssessedTax`), so each
   metric lists concepts in order of preference.
2. Every filing repeats earlier periods as comparatives, so the same period appears many times.
   We keep the most recently filed value (it includes restatements).
3. 10-Qs report quarter *and* year-to-date figures. We keep only ~3-month periods for quarterly
   data and ~12-month periods from 10-Ks for annual data. (Cash-flow statements in 10-Qs are
   year-to-date only, so quarterly cash flow is usually empty; use annual.)
"""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from sentinel.config import Settings
from sentinel.data.companies import Company
from sentinel.data.http import DataSourceError, MinInterval, TTLCache, get_json, get_text
from sentinel.data.numbers import per_share, usd

Period = Literal["annual", "quarterly"]

API = "https://data.sec.gov"
ARCHIVES = "https://www.sec.gov/Archives/edgar/data"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"

# GAP G11: per-process limiter; several workers together would exceed the SEC limit.
rate_limit = MinInterval(0.12)  # SEC allows 10 requests a second; stay a little under
cache = TTLCache()
FACTS_TTL_S = 6 * 3600  # new filings arrive a few times a quarter
FILINGS_TTL_S = 30 * 60
TICKERS_TTL_S = 24 * 3600  # new listings are rare

# metric -> (unit, XBRL concepts in order of preference)
METRICS: dict[str, tuple[str, list[str]]] = {
    "revenue": (
        "USD",
        ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
    ),
    "gross_profit": ("USD", ["GrossProfit"]),
    "operating_income": ("USD", ["OperatingIncomeLoss"]),
    "net_income": ("USD", ["NetIncomeLoss"]),
    "eps_diluted": ("USD/shares", ["EarningsPerShareDiluted"]),
    "research_and_development": ("USD", ["ResearchAndDevelopmentExpense"]),
    "operating_cash_flow": ("USD", ["NetCashProvidedByUsedInOperatingActivities"]),
    "capital_expenditure": ("USD", ["PaymentsToAcquirePropertyPlantAndEquipment"]),
}

DEFAULT_FORMS = ("10-K", "10-Q", "8-K")


def filing_index_url(cik: int, accession: str) -> str:
    return f"{ARCHIVES}/{cik}/{accession.replace('-', '')}/{accession}-index.htm"


async def lookup_company(ticker: str, settings: Settings) -> Company:
    """Find a company by (normalised) ticker in the SEC's ticker file, e.g. "BRK.B"."""

    async def fetch() -> dict[str, Company]:
        # {"0": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"}, "1": ...}
        rows = await _get(TICKERS_URL, settings)
        companies = {}
        for row in rows.values():
            symbol = row["ticker"].upper().replace("-", ".")  # the SEC writes BRK-B
            companies[symbol] = Company(symbol, row["title"], int(row["cik_str"]))
        return companies

    companies: dict[str, Company] = await cache.get_or_fetch("tickers", TICKERS_TTL_S, fetch)
    company = companies.get(ticker)
    if company is None:
        raise DataSourceError(
            f"{ticker} is not in the SEC's list of company tickers "
            "(funds and companies that don't file with the SEC aren't available)"
        )
    return company


async def financials(
    company: Company, period: Period, limit: int, settings: Settings
) -> list[dict[str, Any]]:
    """Key figures for the latest `limit` fiscal years or quarters, newest first."""

    async def fetch() -> dict[str, list[dict[str, Any]]]:
        facts = await _get(f"{API}/api/xbrl/companyfacts/CIK{company.cik:010d}.json", settings)
        # Cache the small extracted tables, not the raw document (several MB per company).
        return {p: extract_financials(facts, company.cik, p) for p in ("annual", "quarterly")}

    tables = await cache.get_or_fetch(f"facts:{company.cik}", FACTS_TTL_S, fetch)
    rows: list[dict[str, Any]] = tables[period][:limit]
    if not rows:
        raise DataSourceError(f"SEC EDGAR has no {period} XBRL figures for {company.ticker} yet")
    return rows


async def recent_filings(
    company: Company, forms: list[str] | None, limit: int, settings: Settings
) -> list[dict[str, Any]]:
    """The company's most recent filings of the given form types, newest first."""

    async def fetch() -> list[dict[str, Any]]:
        return parse_filings(
            await _get(f"{API}/submissions/CIK{company.cik:010d}.json", settings), company.cik
        )

    filings: list[dict[str, Any]] = await cache.get_or_fetch(
        f"filings:{company.cik}", FILINGS_TTL_S, fetch
    )
    wanted = {f.strip().upper() for f in (forms or DEFAULT_FORMS)}
    # "10-K" also matches its amendment "10-K/A".
    matches = [f for f in filings if f["form"].split("/")[0] in wanted or f["form"] in wanted]
    if not matches:
        raise DataSourceError(f"No recent {', '.join(sorted(wanted))} filings for {company.ticker}")
    return matches[:limit]


async def fetch_document(url: str, settings: Settings) -> str:
    """Download a filing document (HTML) from the SEC archives."""
    await rate_limit.wait()
    return await get_text(
        url, source="SEC EDGAR", headers=_headers(settings), timeout_s=settings.data_timeout_s
    )


async def _get(url: str, settings: Settings) -> Any:
    await rate_limit.wait()
    return await get_json(
        url, source="SEC EDGAR", headers=_headers(settings), timeout_s=settings.data_timeout_s
    )


def _headers(settings: Settings) -> dict[str, str]:
    if not settings.sec_user_agent:
        raise DataSourceError(
            "SEC EDGAR is not configured: set SENTINEL_SEC_USER_AGENT to your name and email"
        )
    return {"User-Agent": settings.sec_user_agent}


# --- parsing (pure functions, tested against recorded documents) -----------------------------


def extract_financials(facts: dict[str, Any], cik: int, period: Period) -> list[dict[str, Any]]:
    """Turn a company-facts document into rows of key figures, one per period, newest first."""
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    series = {
        name: _series(us_gaap, unit, concepts, period) for name, (unit, concepts) in METRICS.items()
    }
    period_ends = sorted({end for values in series.values() for end in values}, reverse=True)

    rows = []
    for end in period_ends[:8]:
        # Any figure for this period tells us its dates and which filing reported it.
        first = next(series[name][end] for name in METRICS if end in series[name])
        row: dict[str, Any] = {
            "period_start": first["start"],
            "period_end": end,
            "form": first["form"],
            "filed": first["filed"],
            "source": filing_index_url(cik, first["accn"]),
        }
        for name, (unit, _) in METRICS.items():
            fact = series[name].get(end)
            if fact is None:
                row[name] = None
            elif unit == "USD/shares":
                row[name] = per_share(fact["val"])
            else:
                row[name] = usd(fact["val"])
        rows.append(row)
    return rows


def _series(
    us_gaap: dict[str, Any], unit: str, concepts: list[str], period: Period
) -> dict[str, dict[str, Any]]:
    """Period end date -> fact. Earlier concepts win; within a concept, the latest filing wins."""
    merged: dict[str, dict[str, Any]] = {}
    for concept in reversed(concepts):  # the preferred concept goes last, so it overwrites
        latest: dict[str, dict[str, Any]] = {}
        for fact in us_gaap.get(concept, {}).get("units", {}).get(unit, []):
            if not _is_wanted(fact, period):
                continue
            current = latest.get(fact["end"])
            if current is None or fact["filed"] > current["filed"]:
                latest[fact["end"]] = fact
        merged.update(latest)
    return merged


def _is_wanted(fact: dict[str, Any], period: Period) -> bool:
    """A full fiscal year from a 10-K (annual), or a single quarter from a 10-Q (quarterly)."""
    if not all(key in fact for key in ("start", "end", "val", "accn", "form", "filed")):
        return False
    days = (date.fromisoformat(fact["end"]) - date.fromisoformat(fact["start"])).days
    if period == "annual":
        return fact["form"].startswith("10-K") and 350 <= days <= 380
    return fact["form"].startswith("10-Q") and 80 <= days <= 100


def parse_filings(submissions: dict[str, Any], cik: int) -> list[dict[str, Any]]:
    """The `filings.recent` table (one list per column) as one dict per filing."""
    recent = submissions.get("filings", {}).get("recent", {})
    rows = zip(
        recent.get("form", []),
        recent.get("filingDate", []),
        recent.get("reportDate", []),
        recent.get("accessionNumber", []),
        recent.get("primaryDocument", []),
        strict=False,
    )
    return [
        {
            "form": form,
            "filed": filed,
            "period": period or None,  # 8-Ks have no report period
            "url": f"{ARCHIVES}/{cik}/{accession.replace('-', '')}/{document}",
        }
        for form, filed, period, accession, document in rows
    ]

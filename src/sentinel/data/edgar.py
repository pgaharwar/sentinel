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
   data and ~12-month periods from 10-Ks for annual data.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from sentinel.config import Settings
from sentinel.data.companies import Company
from sentinel.data.http import DataSourceError, MinInterval, TTLCache, get_json
from sentinel.data.numbers import per_share, usd

Period = Literal["annual", "quarterly"]

API = "https://data.sec.gov"
ARCHIVES = "https://www.sec.gov/Archives/edgar/data"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"

rate_limit = MinInterval(0.12)  # SEC allows 10 requests a second; stay a little under
cache = TTLCache()
FACTS_TTL_S = 6 * 3600  # new filings arrive a few times a quarter
FILINGS_TTL_S = 30 * 60
TICKERS_TTL_S = 24 * 3600  # new listings are rare

# metric -> (unit, is a point in time (balance sheet) rather than a period, concepts by preference)
METRICS: dict[str, tuple[str, bool, list[str]]] = {
    "revenue": (
        "USD",
        False,
        ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
    ),
    "gross_profit": ("USD", False, ["GrossProfit"]),
    "operating_income": ("USD", False, ["OperatingIncomeLoss"]),
    "net_income": ("USD", False, ["NetIncomeLoss"]),
    "eps_diluted": ("USD/shares", False, ["EarningsPerShareDiluted"]),
    "research_and_development": ("USD", False, ["ResearchAndDevelopmentExpense"]),
    "operating_cash_flow": ("USD", False, ["NetCashProvidedByUsedInOperatingActivities"]),
    "capital_expenditure": ("USD", False, ["PaymentsToAcquirePropertyPlantAndEquipment"]),
    "cash_and_equivalents": ("USD", True, ["CashAndCashEquivalentsAtCarryingValue"]),
}

DEFAULT_FORMS = ("10-K", "10-Q", "8-K")


def filing_index_url(cik: int, accession: str) -> str:
    return f"{ARCHIVES}/{cik}/{accession.replace('-', '')}/{accession}-index.htm"


async def lookup_company(ticker: str, settings: Settings) -> Company:
    """Find a company by (normalised) ticker in the SEC's ticker file, e.g. "BRK.B"."""

    async def fetch() -> dict[str, Company]:
        rows = await _get(TICKERS_URL, settings)  # {"0": {"cik_str": 1045810, "ticker": ...}}
        companies = {}
        for row in rows.values():
            if isinstance(row, dict) and row.get("ticker") and row.get("cik_str"):
                symbol = str(row["ticker"]).upper().replace("-", ".")
                companies[symbol] = Company(
                    symbol, str(row.get("title", symbol)), int(row["cik_str"])
                )
        if not companies:
            raise DataSourceError("SEC EDGAR returned an empty ticker list")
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


async def _get(url: str, settings: Settings) -> Any:
    if not settings.sec_user_agent:
        raise DataSourceError(
            "SEC EDGAR is not configured: set SENTINEL_SEC_USER_AGENT to your name and email"
        )
    await rate_limit.wait()
    return await get_json(
        url,
        source="SEC EDGAR",
        headers={"User-Agent": settings.sec_user_agent},
        timeout_s=settings.data_timeout_s,
    )


# --- parsing (pure functions, tested against recorded documents) -----------------------------


def extract_financials(facts: dict[str, Any], cik: int, period: Period) -> list[dict[str, Any]]:
    """Turn a company-facts document into rows of key figures, one per period, newest first."""
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    series = {
        name: _series(us_gaap, unit, instant, concepts, period)
        for name, (unit, instant, concepts) in METRICS.items()
    }
    period_metrics = [name for name, (_, instant, _) in METRICS.items() if not instant]
    period_ends = sorted({end for name in period_metrics for end in series[name]}, reverse=True)

    rows = []
    for end in period_ends[:8]:
        # The first period metric found for this period tells us which filing it came from.
        anchor = next(series[name][end] for name in period_metrics if end in series[name])
        row: dict[str, Any] = {
            "period_start": anchor.get("start"),
            "period_end": end,
            "form": anchor.get("form"),
            "filed": anchor.get("filed"),
            "source": filing_index_url(cik, anchor["accn"]),
        }
        for name, (unit, _, _) in METRICS.items():
            fact = series[name].get(end)
            if fact is None:
                row[name] = None
            else:
                row[name] = per_share(fact["val"]) if unit == "USD/shares" else usd(fact["val"])
        rows.append(row)
    return rows


def _series(
    us_gaap: dict[str, Any], unit: str, instant: bool, concepts: list[str], period: Period
) -> dict[str, dict[str, Any]]:
    """period end date -> fact, preferring earlier concepts and, within one, the latest filing."""
    merged: dict[str, dict[str, Any]] = {}
    for concept in reversed(concepts):  # the preferred concept goes last, so it overwrites
        latest: dict[str, dict[str, Any]] = {}
        for fact in us_gaap.get(concept, {}).get("units", {}).get(unit, []):
            if not _is_wanted(fact, instant, period):
                continue
            current = latest.get(fact["end"])
            if current is None or fact.get("filed", "") > current.get("filed", ""):
                latest[fact["end"]] = fact
        merged.update(latest)
    return merged


def _is_wanted(fact: dict[str, Any], instant: bool, period: Period) -> bool:
    if "end" not in fact or "val" not in fact or "accn" not in fact:
        return False
    form = fact.get("form", "")
    if period == "annual" and not form.startswith(("10-K", "20-F", "40-F")):
        return False
    if period == "quarterly" and not form.startswith("10-Q"):
        return False
    if instant:
        return True
    if "start" not in fact:
        return False
    days = (date.fromisoformat(fact["end"]) - date.fromisoformat(fact["start"])).days
    return 350 <= days <= 380 if period == "annual" else 80 <= days <= 100


def parse_filings(submissions: dict[str, Any], cik: int) -> list[dict[str, Any]]:
    """The `filings.recent` table of a submissions document, as one dict per filing."""
    recent = submissions.get("filings", {}).get("recent", {})
    forms = recent.get("form") or []
    accessions = recent.get("accessionNumber") or []
    filed = recent.get("filingDate") or []
    report_dates = recent.get("reportDate") or []
    documents = recent.get("primaryDocument") or []
    descriptions = recent.get("primaryDocDescription") or []

    def at(column: list[Any], i: int) -> Any:
        return column[i] if i < len(column) and column[i] else None

    filings = []
    for i, form in enumerate(forms):
        accession = at(accessions, i)
        if not accession:
            continue
        document = at(documents, i)
        url = (
            f"{ARCHIVES}/{cik}/{accession.replace('-', '')}/{document}"
            if document
            else filing_index_url(cik, accession)
        )
        filings.append(
            {
                "form": form,
                "filed": at(filed, i),
                "period": at(report_dates, i),
                "description": at(descriptions, i),
                "url": url,
            }
        )
    return filings

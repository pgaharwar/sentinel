"""Number formatting for tool output. Models misread long digit strings, so "$60.92B" it is."""

from __future__ import annotations


def usd(value: float) -> str:
    """60922000000 -> '$60.92B', -1.2e9 -> '-$1.20B', 812300000 -> '$812.30M'."""
    sign = "-" if value < 0 else ""
    amount = abs(value)
    for size, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if amount >= size:
            return f"{sign}${amount / size:,.2f}{suffix}"
    return f"{sign}${amount:,.0f}"


def per_share(value: float) -> str:
    return f"-${abs(value):,.2f}" if value < 0 else f"${value:,.2f}"

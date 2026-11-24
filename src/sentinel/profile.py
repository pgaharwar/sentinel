"""Long-term memory: a small per-user profile, kept across conversations.

Conversation memory (`memory.py`) ends with the session. The profile holds what should outlive
it: the tickers the user follows (the watchlist, which autonomous briefs will use) and standing
preferences ("figures in billions", "focus on data-center revenue").

- **Explicit only.** The agent writes the profile with its `update_profile` tool when the user
  asks it to remember or forget something; nothing is extracted from conversations on the side.
  Precise and easy to review; automatic extraction (Mem0-style) is the alternative
  (docs/MEMORY.md, sections 7 and 10).
- **Read on every turn.** The profile is small, so the agent adds it to its system prompt each
  time, rather than searching it.
- **Stored in LangGraph's store** (`AsyncPostgresStore`, opened with the checkpointer), under
  the namespace `("profile", user_id)`: one document per user.
- **Behind these functions** (load, save, apply an update, format), so the backend can change
  without touching the agent: the adapter rule.

Market data never goes in the profile: prices and figures come from tools every time.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from langgraph.store.base import BaseStore

KEY = "profile"
MAX_WATCHLIST = 30
MAX_PREFERENCES = 20


@dataclass
class Profile:
    watchlist: list[str] = field(default_factory=list)  # tickers, upper case
    preferences: list[str] = field(default_factory=list)  # short sentences, as the user said them


def namespace(user_id: str) -> tuple[str, ...]:
    return ("profile", user_id)


async def load_profile(store: BaseStore | None, user_id: str) -> Profile:
    """The user's profile; empty when there's none yet or no store at all."""
    if store is None:
        return Profile()
    item = await store.aget(namespace(user_id), KEY)
    return Profile(**item.value) if item else Profile()


async def save_profile(store: BaseStore, user_id: str, profile: Profile) -> None:
    await store.aput(namespace(user_id), KEY, asdict(profile))


async def delete_profile(store: BaseStore, user_id: str) -> None:
    await store.adelete(namespace(user_id), KEY)


def apply_update(
    profile: Profile,
    watchlist_add: list[str] | None = None,
    watchlist_remove: list[str] | None = None,
    preferences_add: list[str] | None = None,
    preferences_remove: list[str] | None = None,
) -> Profile:
    """A new profile with the changes applied: tickers upper-cased, no duplicates, capped.
    Removals are applied after additions, so naming something in both forgets it."""
    watchlist = list(profile.watchlist)
    for ticker in watchlist_add or []:
        ticker = ticker.strip().upper()
        if ticker and ticker not in watchlist:
            watchlist.append(ticker)
    removed_tickers = {t.strip().upper() for t in watchlist_remove or []}
    watchlist = [t for t in watchlist if t not in removed_tickers]

    preferences = list(profile.preferences)
    for preference in preferences_add or []:
        preference = preference.strip()
        if preference and preference.lower() not in {p.lower() for p in preferences}:
            preferences.append(preference)
    removed = {p.strip().lower() for p in preferences_remove or []}
    preferences = [p for p in preferences if p.lower() not in removed]
    # Newest kept when over the cap: a profile is read into every prompt, so it stays small.
    return Profile(watchlist[-MAX_WATCHLIST:], preferences[-MAX_PREFERENCES:])


# GAP G23: preferences are user text replayed into every system prompt, unreviewed.
def format_for_prompt(profile: Profile) -> str:
    """The profile as a system-prompt section, or "" when it's empty."""
    lines = []
    if profile.watchlist:
        lines.append(f"- Watchlist: {', '.join(profile.watchlist)}")
    lines += [f"- Preference: {p}" for p in profile.preferences]
    if not lines:
        return ""
    return "\n\nWhat you know about this user (from earlier conversations):\n" + "\n".join(lines)

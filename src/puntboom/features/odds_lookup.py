"""Look up real bookmaker odds for matches."""

import logging
from collections import defaultdict
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from puntboom.models.odds import OddsSnapshot

logger = logging.getLogger(__name__)

# Common suffixes to strip when matching football team names
# Odds use "Arsenal", game tables use "Arsenal FC"
_FOOTBALL_SUFFIXES = (" FC", " AFC", " SC", " CF")


def _normalize_name(name: str) -> str:
    """Normalize a team name for matching by lowercasing, stripping suffixes, and removing hyphens."""
    n = name.strip().lower()
    for suffix in _FOOTBALL_SUFFIXES:
        if n.endswith(suffix.lower()):
            n = n[: -len(suffix)].rstrip()
    # Remove hyphens to handle "Saint-Germain" vs "Saint Germain"
    n = n.replace("-", " ")
    return n


async def get_match_odds(
    session: AsyncSession,
    sport: str,
    home_name: str,
    away_name: str,
    match_date: datetime,
) -> dict[str, float | None]:
    """Look up average bookmaker h2h odds for a match.

    Matches by sport + team name (normalized) + closest snapshot to match date.

    Returns:
        Dict with 'odds_home', 'odds_draw', 'odds_away' (None when not found).
    """
    norm_home = _normalize_name(home_name)
    norm_away = _normalize_name(away_name)

    # Query all h2h snapshots for this sport
    # We filter to the latest snapshot_time group to get pre-match odds
    result = await session.execute(
        select(OddsSnapshot)
        .where(
            OddsSnapshot.sport == sport,
            OddsSnapshot.market == "h2h",
            OddsSnapshot.snapshot_time <= match_date,
        )
        .order_by(OddsSnapshot.snapshot_time.desc())
        .limit(500)
    )
    snapshots = result.scalars().all()

    # Find snapshots that match our team names
    matching = []
    for snap in snapshots:
        n1 = _normalize_name(snap.outcome1_label)
        n2 = _normalize_name(snap.outcome2_label)
        if (n1 == norm_home and n2 == norm_away) or (n1 == norm_away and n2 == norm_home):
            matching.append(snap)

    if not matching:
        return {"odds_home": None, "odds_draw": None, "odds_away": None}

    # Use the most recent snapshot time group
    latest_time = matching[0].snapshot_time
    latest_match_id = matching[0].match_external_id
    group = [s for s in matching if s.match_external_id == latest_match_id]

    return _average_odds(group, norm_home, norm_away)


def _average_odds(
    snapshots: list, norm_home: str, norm_away: str
) -> dict[str, float | None]:
    """Average odds across bookmakers for a snapshot group."""
    home_odds_list = []
    away_odds_list = []
    draw_odds_list = []

    for snap in snapshots:
        n1 = _normalize_name(snap.outcome1_label)
        if n1 == norm_home:
            home_odds_list.append(snap.outcome1_odds)
            away_odds_list.append(snap.outcome2_odds)
        else:
            home_odds_list.append(snap.outcome2_odds)
            away_odds_list.append(snap.outcome1_odds)

        if snap.outcome3_label and snap.outcome3_odds:
            draw_odds_list.append(snap.outcome3_odds)

    odds_home = sum(home_odds_list) / len(home_odds_list) if home_odds_list else None
    odds_away = sum(away_odds_list) / len(away_odds_list) if away_odds_list else None
    odds_draw = sum(draw_odds_list) / len(draw_odds_list) if draw_odds_list else None

    return {
        "odds_home": round(odds_home, 3) if odds_home else None,
        "odds_draw": round(odds_draw, 3) if odds_draw else None,
        "odds_away": round(odds_away, 3) if odds_away else None,
    }


async def preload_sport_odds(
    session: AsyncSession, sport: str
) -> dict[tuple[str, str], dict[str, float | None]]:
    """Preload all h2h odds for a sport into an in-memory lookup dict.

    Returns:
        Dict keyed by (normalized_home_name, normalized_away_name) -> odds dict.
        Each match's odds are averaged across bookmakers using the latest snapshot.
    """
    result = await session.execute(
        select(OddsSnapshot)
        .where(
            OddsSnapshot.sport == sport,
            OddsSnapshot.market == "h2h",
        )
        .order_by(OddsSnapshot.snapshot_time.desc())
    )
    snapshots = result.scalars().all()

    # Group by match_external_id (each unique match)
    by_match: dict[str, list] = defaultdict(list)
    for snap in snapshots:
        by_match[snap.match_external_id].append(snap)

    lookup: dict[tuple[str, str], dict[str, float | None]] = {}

    for match_id, group in by_match.items():
        if not group:
            continue

        snap0 = group[0]
        n1 = _normalize_name(snap0.outcome1_label)
        n2 = _normalize_name(snap0.outcome2_label)

        # outcome1 is listed first (typically home), outcome2 is second (away)
        odds = _average_odds(group, n1, n2)

        # Store under both orderings so lookup works regardless of which team is home
        lookup[(n1, n2)] = odds
        # Also store reversed with swapped home/away
        lookup[(n2, n1)] = {
            "odds_home": odds["odds_away"],
            "odds_draw": odds["odds_draw"],
            "odds_away": odds["odds_home"],
        }

    logger.info(f"Preloaded {len(by_match)} match odds for {sport}")
    return lookup


def lookup_odds(
    odds_cache: dict[tuple[str, str], dict[str, float | None]],
    home_name: str,
    away_name: str,
) -> dict[str, float | None]:
    """Look up odds from a preloaded cache by team names.

    Returns:
        Odds dict or default None values if not found.
    """
    key = (_normalize_name(home_name), _normalize_name(away_name))
    return odds_cache.get(key, {"odds_home": None, "odds_draw": None, "odds_away": None})

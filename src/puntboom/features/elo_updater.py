"""Recalculate ELO ratings from historical game results."""

import logging

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from puntboom.database import async_session
from puntboom.features.elo import EloRatingSystem
from puntboom.models.football import FootballMatch, FootballTeam
from puntboom.models.basketball import BasketballGame, BasketballTeam
from puntboom.models.hockey import HockeyGame, HockeyTeam

logger = logging.getLogger(__name__)

# Sport-specific ELO configs (matching the values used in feature builders)
FOOTBALL_ELO = EloRatingSystem(k_factor=20.0, home_advantage=30.0)
BASKETBALL_ELO = EloRatingSystem(k_factor=20.0, home_advantage=100.0)
HOCKEY_ELO = EloRatingSystem(k_factor=20.0, home_advantage=15.0)

RESULT_MAP = {"H": 1.0, "D": 0.5, "A": 0.0}


async def update_all_elo_ratings() -> dict[str, int]:
    """Recalculate ELO ratings for all sports from scratch.

    Iterates through all finished games chronologically and applies
    ELO updates. Writes final ratings back to team records.

    Returns:
        Dict with count of games processed per sport.
    """
    async with async_session() as session:
        counts = {}
        counts["football"] = await _update_football_elo(session)
        counts["basketball"] = await _update_basketball_elo(session)
        counts["hockey"] = await _update_hockey_elo(session)
        await session.commit()

    logger.info(f"ELO ratings updated: {counts}")
    return counts


async def _update_football_elo(session: AsyncSession) -> int:
    """Recalculate ELO for all football teams."""
    # Reset all ratings to default
    await session.execute(
        update(FootballTeam).values(elo_rating=1500.0)
    )

    # Load all finished matches chronologically
    result = await session.execute(
        select(FootballMatch)
        .where(FootballMatch.status == "FINISHED", FootballMatch.result.isnot(None))
        .order_by(FootballMatch.match_date)
    )
    matches = result.scalars().all()

    # In-memory ratings dict keyed by team ID
    ratings: dict[int, float] = {}
    count = 0

    for match in matches:
        home_actual = RESULT_MAP.get(match.result)
        if home_actual is None:
            continue

        home_r = ratings.get(match.home_team_id, 1500.0)
        away_r = ratings.get(match.away_team_id, 1500.0)

        new_home, new_away = FOOTBALL_ELO.update_ratings(home_r, away_r, home_actual)
        ratings[match.home_team_id] = new_home
        ratings[match.away_team_id] = new_away
        count += 1

    # Write final ratings back to team records
    for team_id, rating in ratings.items():
        await session.execute(
            update(FootballTeam)
            .where(FootballTeam.id == team_id)
            .values(elo_rating=round(rating, 1))
        )

    logger.info(f"Football ELO: processed {count} matches, updated {len(ratings)} teams")
    return count


async def _update_basketball_elo(session: AsyncSession) -> int:
    """Recalculate ELO for all basketball teams."""
    await session.execute(
        update(BasketballTeam).values(elo_rating=1500.0)
    )

    result = await session.execute(
        select(BasketballGame)
        .where(BasketballGame.status == "FINISHED", BasketballGame.result.isnot(None))
        .order_by(BasketballGame.game_date)
    )
    games = result.scalars().all()

    ratings: dict[int, float] = {}
    count = 0

    for game in games:
        home_actual = RESULT_MAP.get(game.result)
        if home_actual is None:
            continue

        home_r = ratings.get(game.home_team_id, 1500.0)
        away_r = ratings.get(game.away_team_id, 1500.0)

        new_home, new_away = BASKETBALL_ELO.update_ratings(home_r, away_r, home_actual)
        ratings[game.home_team_id] = new_home
        ratings[game.away_team_id] = new_away
        count += 1

    for team_id, rating in ratings.items():
        await session.execute(
            update(BasketballTeam)
            .where(BasketballTeam.id == team_id)
            .values(elo_rating=round(rating, 1))
        )

    logger.info(f"Basketball ELO: processed {count} games, updated {len(ratings)} teams")
    return count


async def _update_hockey_elo(session: AsyncSession) -> int:
    """Recalculate ELO for all hockey teams."""
    await session.execute(
        update(HockeyTeam).values(elo_rating=1500.0)
    )

    result = await session.execute(
        select(HockeyGame)
        .where(HockeyGame.status == "FINISHED", HockeyGame.result.isnot(None))
        .order_by(HockeyGame.game_date)
    )
    games = result.scalars().all()

    ratings: dict[int, float] = {}
    count = 0

    for game in games:
        home_actual = RESULT_MAP.get(game.result)
        if home_actual is None:
            continue

        home_r = ratings.get(game.home_team_id, 1500.0)
        away_r = ratings.get(game.away_team_id, 1500.0)

        new_home, new_away = HOCKEY_ELO.update_ratings(home_r, away_r, home_actual)
        ratings[game.home_team_id] = new_home
        ratings[game.away_team_id] = new_away
        count += 1

    for team_id, rating in ratings.items():
        await session.execute(
            update(HockeyTeam)
            .where(HockeyTeam.id == team_id)
            .values(elo_rating=round(rating, 1))
        )

    logger.info(f"Hockey ELO: processed {count} games, updated {len(ratings)} teams")
    return count

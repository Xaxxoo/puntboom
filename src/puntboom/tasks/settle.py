"""Settle predictions against actual match results."""

import logging
from datetime import datetime, timezone

from sqlalchemy import select, and_
from sqlalchemy.ext.asyncio import AsyncSession

from puntboom.database import async_session
from puntboom.features.elo_updater import update_all_elo_ratings
from puntboom.models.prediction import Prediction
from puntboom.models.football import FootballMatch
from puntboom.models.basketball import BasketballGame
from puntboom.models.hockey import HockeyGame

logger = logging.getLogger(__name__)


async def settle_all() -> dict:
    """Settle all unsettled predictions that have actual results."""
    logger.info("Starting prediction settlement")
    results = {"football": 0, "basketball": 0, "hockey": 0, "tennis": 0}

    async with async_session() as session:
        await _settle_football(session, results)
        await _settle_basketball(session, results)
        await _settle_hockey(session, results)
        await session.commit()

    total = sum(results.values())
    logger.info(f"Settled {total} predictions: {results}")

    # Update ELO ratings after settlement so they reflect newly finished games
    if total > 0:
        await update_all_elo_ratings()

    return results


async def _settle_football(session: AsyncSession, results: dict) -> None:
    """Settle football predictions."""
    preds_res = await session.execute(
        select(Prediction).where(
            and_(
                Prediction.sport == "football",
                Prediction.actual_outcome.is_(None),
            )
        )
    )
    preds = preds_res.scalars().all()

    for pred in preds:
        match_res = await session.execute(
            select(FootballMatch).where(
                FootballMatch.external_id == pred.match_external_id,
                FootballMatch.status == "FINISHED",
            )
        )
        match = match_res.scalar_one_or_none()
        if not match or match.result is None:
            continue

        pred.actual_outcome = match.result
        pred.is_correct = pred.predicted_outcome == match.result

        # Settle O/U
        if (
            match.home_score is not None
            and match.away_score is not None
            and pred.total_line is not None
        ):
            total_goals = match.home_score + match.away_score
            actual_ou = "Over" if total_goals > pred.total_line else "Under"
            pred.actual_total = actual_ou
            if pred.predicted_total:
                pred.is_total_correct = pred.predicted_total == actual_ou

        results["football"] += 1
        logger.debug(
            f"Settled football: {pred.home_team} vs {pred.away_team} "
            f"pred={pred.predicted_outcome} actual={match.result} "
            f"correct={pred.is_correct}"
        )


async def _settle_basketball(session: AsyncSession, results: dict) -> None:
    """Settle basketball predictions."""
    preds_res = await session.execute(
        select(Prediction).where(
            and_(
                Prediction.sport == "basketball",
                Prediction.actual_outcome.is_(None),
            )
        )
    )
    preds = preds_res.scalars().all()

    for pred in preds:
        # Try both regular and odds-prefixed external IDs
        game = None
        for ext_id in [pred.match_external_id]:
            game_res = await session.execute(
                select(BasketballGame).where(
                    BasketballGame.external_id == ext_id,
                    BasketballGame.status == "FINISHED",
                )
            )
            game = game_res.scalar_one_or_none()
            if game:
                break

        if not game or game.result is None:
            continue

        pred.actual_outcome = game.result
        pred.is_correct = pred.predicted_outcome == game.result

        # Settle O/U
        if (
            game.home_score is not None
            and game.away_score is not None
            and pred.total_line is not None
        ):
            total_points = game.home_score + game.away_score
            actual_ou = "Over" if total_points > pred.total_line else "Under"
            pred.actual_total = actual_ou
            if pred.predicted_total:
                pred.is_total_correct = pred.predicted_total == actual_ou

        results["basketball"] += 1


async def _settle_hockey(session: AsyncSession, results: dict) -> None:
    """Settle hockey predictions."""
    preds_res = await session.execute(
        select(Prediction).where(
            and_(
                Prediction.sport == "hockey",
                Prediction.actual_outcome.is_(None),
            )
        )
    )
    preds = preds_res.scalars().all()

    for pred in preds:
        game_res = await session.execute(
            select(HockeyGame).where(
                HockeyGame.external_id == pred.match_external_id,
                HockeyGame.status == "FINISHED",
            )
        )
        game = game_res.scalar_one_or_none()
        if not game or game.result is None:
            continue

        pred.actual_outcome = game.result
        pred.is_correct = pred.predicted_outcome == game.result

        # Settle O/U
        if (
            game.home_score is not None
            and game.away_score is not None
            and pred.total_line is not None
        ):
            total_goals = game.home_score + game.away_score
            actual_ou = "Over" if total_goals > pred.total_line else "Under"
            pred.actual_total = actual_ou
            if pred.predicted_total:
                pred.is_total_correct = pred.predicted_total == actual_ou

        results["hockey"] += 1
        logger.debug(
            f"Settled hockey: {pred.home_team} vs {pred.away_team} "
            f"pred={pred.predicted_outcome} actual={game.result} "
            f"correct={pred.is_correct}"
        )

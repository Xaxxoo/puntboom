"""Ingest NBA scheduled games from The Odds API."""

import asyncio
import httpx
import logging
from datetime import datetime
from sqlalchemy import select
from puntboom.database import async_session, init_db
from puntboom.models.basketball import BasketballGame, BasketballTeam

logging.basicConfig(level=logging.WARNING)

API_KEY = "0700dcb68f4c6cdde453fc35a42327e6"

# Odds API names that differ from BallDontLie
NAME_ALIASES = {
    "Los Angeles Clippers": "LA Clippers",
}


async def _find_team(session, name: str) -> BasketballTeam | None:
    """Find an existing team by name, trying aliases."""
    canonical = NAME_ALIASES.get(name, name)
    res = await session.execute(
        select(BasketballTeam).where(BasketballTeam.name == canonical)
    )
    return res.scalar_one_or_none()


async def ingest():
    await init_db()

    resp = httpx.get(
        "https://api.the-odds-api.com/v4/sports/basketball_nba/odds",
        params={
            "apiKey": API_KEY,
            "regions": "us",
            "markets": "h2h",
            "oddsFormat": "decimal",
        },
    )
    if resp.status_code != 200:
        print(f"Error: {resp.status_code} {resp.text[:200]}")
        return

    games = resp.json()
    print(f"Fetched {len(games)} NBA games from Odds API")
    print(f"Requests remaining: {resp.headers.get('x-requests-remaining', 'N/A')}")

    async with async_session() as session:
        created = 0
        skipped = 0
        for g in games:
            ext_id = f'odds_nba_{g["id"]}'

            existing = await session.execute(
                select(BasketballGame).where(BasketballGame.external_id == ext_id)
            )
            if existing.scalar_one_or_none():
                continue

            home_name = g["home_team"]
            away_name = g["away_team"]

            home_team = await _find_team(session, home_name)
            away_team = await _find_team(session, away_name)
            if not home_team or not away_team:
                missing = []
                if not home_team:
                    missing.append(home_name)
                if not away_team:
                    missing.append(away_name)
                print(f"  SKIP: {home_name} vs {away_name} — unknown team(s): {missing}")
                skipped += 1
                continue

            game_date = datetime.fromisoformat(
                g["commence_time"].replace("Z", "+00:00")
            )

            game = BasketballGame(
                external_id=ext_id,
                home_team_id=home_team.id,
                away_team_id=away_team.id,
                game_date=game_date,
                season=2026,
                status="SCHEDULED",
            )
            session.add(game)
            created += 1
            print(f"  NBA: {home_name} vs {away_name} ({game_date.strftime('%Y-%m-%d %H:%M')})")

        await session.commit()
        print(f"Created {created} NBA scheduled games ({skipped} skipped)")


asyncio.run(ingest())

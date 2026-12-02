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
        for g in games:
            ext_id = f'odds_nba_{g["id"]}'

            existing = await session.execute(
                select(BasketballGame).where(BasketballGame.external_id == ext_id)
            )
            if existing.scalar_one_or_none():
                continue

            home_name = g["home_team"]
            away_name = g["away_team"]

            for team_name in [home_name, away_name]:
                team_ext = f"odds_nba_{team_name}"
                team_res = await session.execute(
                    select(BasketballTeam).where(
                        BasketballTeam.external_id == team_ext
                    )
                )
                if not team_res.scalar_one_or_none():
                    team = BasketballTeam(
                        external_id=team_ext,
                        name=team_name,
                        abbreviation=team_name[:10],
                        conference="NBA",
                        division=None,
                    )
                    session.add(team)
                    await session.flush()

            home_res = await session.execute(
                select(BasketballTeam).where(
                    BasketballTeam.external_id == f"odds_nba_{home_name}"
                )
            )
            away_res = await session.execute(
                select(BasketballTeam).where(
                    BasketballTeam.external_id == f"odds_nba_{away_name}"
                )
            )
            home_team = home_res.scalar_one_or_none()
            away_team = away_res.scalar_one_or_none()
            if not home_team or not away_team:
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
        print(f"Created {created} NBA scheduled games")


asyncio.run(ingest())

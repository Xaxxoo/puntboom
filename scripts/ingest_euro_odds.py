"""Ingest European hockey schedules from The Odds API."""

import asyncio
import httpx
import logging
from datetime import datetime, timezone
from sqlalchemy import select
from puntboom.database import async_session, init_db
from puntboom.models.hockey import HockeyGame, HockeyTeam

logging.basicConfig(level=logging.WARNING)

API_KEY = "0700dcb68f4c6cdde453fc35a42327e6"

LEAGUE_MAP = {
    "icehockey_liiga": "Liiga",
    "icehockey_sweden_hockey_league": "SHL",
}


async def ingest():
    await init_db()

    async with async_session() as session:
        total_created = 0
        for sport_key, league_name in LEAGUE_MAP.items():
            resp = httpx.get(
                f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds",
                params={
                    "apiKey": API_KEY,
                    "regions": "eu",
                    "markets": "h2h",
                    "oddsFormat": "decimal",
                },
            )
            if resp.status_code != 200:
                print(f"Error fetching {sport_key}: {resp.status_code}")
                continue

            games = resp.json()
            for g in games:
                ext_id = f'odds_{g["id"]}'

                existing = await session.execute(
                    select(HockeyGame).where(HockeyGame.external_id == ext_id)
                )
                if existing.scalar_one_or_none():
                    continue

                home_name = g["home_team"]
                away_name = g["away_team"]

                for team_name in [home_name, away_name]:
                    team_ext = f"eu_odds_{team_name}"
                    team_res = await session.execute(
                        select(HockeyTeam).where(HockeyTeam.external_id == team_ext)
                    )
                    if not team_res.scalar_one_or_none():
                        team = HockeyTeam(
                            external_id=team_ext,
                            name=team_name,
                            abbreviation=team_name[:10],
                            conference=league_name,
                            division=None,
                        )
                        session.add(team)
                        await session.flush()

                home_res = await session.execute(
                    select(HockeyTeam).where(
                        HockeyTeam.external_id == f"eu_odds_{home_name}"
                    )
                )
                away_res = await session.execute(
                    select(HockeyTeam).where(
                        HockeyTeam.external_id == f"eu_odds_{away_name}"
                    )
                )
                home_team = home_res.scalar_one_or_none()
                away_team = away_res.scalar_one_or_none()
                if not home_team or not away_team:
                    continue

                game_date = datetime.fromisoformat(
                    g["commence_time"].replace("Z", "+00:00")
                )

                game = HockeyGame(
                    external_id=ext_id,
                    home_team_id=home_team.id,
                    away_team_id=away_team.id,
                    game_date=game_date,
                    season=league_name,
                    game_type="euro",
                    status="SCHEDULED",
                )
                session.add(game)
                total_created += 1
                print(
                    f"  {league_name}: {home_name} vs {away_name} "
                    f"({game_date.strftime('%Y-%m-%d %H:%M')})"
                )

        await session.commit()
        print(f"Created {total_created} euro hockey games")


asyncio.run(ingest())

"""Collect basketball games from BallDontLie with per-page commits."""

import asyncio
import httpx
import logging
import time
from datetime import datetime, timezone
from sqlalchemy import select
from puntboom.database import async_session, init_db
from puntboom.models.basketball import BasketballGame, BasketballTeam

logging.basicConfig(level=logging.WARNING)

API_KEY = "424587eb-8053-4026-ba5b-ba3a04eabef7"
BASE = "https://api.balldontlie.io/v1"


async def upsert_team(session, data):
    ext_id = str(data["id"])
    r = await session.execute(
        select(BasketballTeam).where(BasketballTeam.external_id == ext_id)
    )
    team = r.scalar_one_or_none()
    if not team:
        team = BasketballTeam(
            external_id=ext_id,
            name=data.get("full_name", data.get("name", "Unknown")),
            abbreviation=data.get("abbreviation"),
            conference=data.get("conference"),
            division=data.get("division"),
        )
        session.add(team)
        await session.flush()
    return team


async def collect():
    await init_db()
    total = 0

    async with async_session() as session:
        for season in [2026]:
            cursor = None
            page = 0
            while True:
                params = {"seasons[]": season, "per_page": 25}
                if cursor:
                    params["cursor"] = cursor

                resp = httpx.get(
                    f"{BASE}/games",
                    params=params,
                    headers={"Authorization": API_KEY},
                )
                if resp.status_code == 429:
                    print(f"  Rate limited on page {page}, waiting 60s...")
                    time.sleep(60)
                    resp = httpx.get(
                        f"{BASE}/games",
                        params=params,
                        headers={"Authorization": API_KEY},
                    )
                    if resp.status_code == 429:
                        print("  Still rate limited, stopping")
                        break

                if resp.status_code != 200:
                    print(f"  Error {resp.status_code}")
                    break

                data = resp.json()
                games_data = data.get("data", [])

                for g in games_data:
                    ext_id = str(g["id"])
                    existing = await session.execute(
                        select(BasketballGame).where(
                            BasketballGame.external_id == ext_id
                        )
                    )
                    if existing.scalar_one_or_none():
                        continue

                    home_team = await upsert_team(session, g.get("home_team", {}))
                    away_team = await upsert_team(session, g.get("visitor_team", {}))

                    game = BasketballGame(external_id=ext_id)
                    session.add(game)
                    game.home_team_id = home_team.id
                    game.away_team_id = away_team.id
                    game.season = g.get("season")

                    date_str = g.get("date", "")
                    if date_str:
                        game.game_date = datetime.fromisoformat(
                            date_str.replace("Z", "+00:00")
                        )

                    game.home_score = g.get("home_team_score")
                    game.away_score = g.get("visitor_team_score")
                    game.status = (
                        "FINISHED"
                        if g.get("status") == "Final"
                        else g.get("status", "SCHEDULED")
                    )

                    if (
                        game.home_score
                        and game.away_score
                        and game.home_score + game.away_score > 0
                    ):
                        game.result = "H" if game.home_score > game.away_score else "A"

                    total += 1

                # Commit each page
                await session.commit()
                page += 1

                meta = data.get("meta", {})
                cursor = meta.get("next_cursor")
                if not cursor:
                    print(f"  Season {season}: {total} games (all pages done)")
                    break

                print(f"  Page {page}: {total} games so far")
                time.sleep(3)

    print(f"Total basketball games collected: {total}")


asyncio.run(collect())

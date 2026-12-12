import os
import urllib.request
import json


def fetch_match_rosters(
    match_key: str, api_key: str | None = None
) -> tuple[list[str], list[str]]:
    """Fetches (red_teams, blue_teams) without the 'frc' prefix from TBA API v3."""
    key = api_key or os.getenv("TBA_API_KEY")
    if not key:
        raise ValueError("Missing TBA_API_KEY environment variable.")

    url = f"https://www.thebluealliance.com/api/v3/match/{match_key}"
    req = urllib.request.Request(
        url,
        headers={
            "X-TBA-Auth-Key": key,
            "User-Agent": "VisionFRC/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    alliances = data.get("alliances", {})
    red_teams = [
        t.removeprefix("frc") for t in alliances.get("red", {}).get("team_keys", [])
    ]
    blue_teams = [
        t.removeprefix("frc") for t in alliances.get("blue", {}).get("team_keys", [])
    ]

    if len(red_teams) != 3 or len(blue_teams) != 3:
        raise ValueError(
            f"Unexpected roster sizes for {match_key}: red={red_teams}, blue={blue_teams}"
        )

    return red_teams, blue_teams

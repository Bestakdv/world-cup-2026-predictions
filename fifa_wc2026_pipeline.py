"""
FIFA World Cup 2026 match prediction pipeline.

Uses leakage-safe pre-tournament features, walk-forward tournament validation,
and a tuned Poisson/classifier ensemble for 2026 group-stage fixtures.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
)
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

DATA_DIR = Path(__file__).resolve().parent / "data"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"

TEAM_ALIASES: dict[str, str] = {
    "United States": "USA",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Cape Verde": "Cabo Verde",
    "West Germany": "Germany",
    "Germany FR": "Germany",
    "Czechoslovakia": "Czechia",
    "Czech Republic": "Czechia",
    "Turkey": "Türkiye",
    "Korea DPR": "Korea DPR",
    "Korea Republic": "Korea Republic",
    "IR Iran": "IR Iran",
    "Côte d'Ivoire": "Côte d'Ivoire",
    "Congo DR": "Congo DR",
    "Serbia and Montenegro": "Serbia",
    "FR Yugoslavia": "Serbia",
    "Yugoslavia": "Serbia",
    "Soviet Union": "Russia",
    "Russia": "Russia",
    "Zaire": "Congo DR",
    "Holland": "Netherlands",
    "Northern Ireland": "Northern Ireland",
    "Republic of Ireland": "Republic of Ireland",
}

EXTERNAL_ELO_ALIASES = {
    "USA": "United States",
    "IR Iran": "Iran",
    "Korea Republic": "South Korea",
    "Côte d'Ivoire": "Ivory Coast",
    "Congo DR": "DR Congo",
    "Cabo Verde": "Cape Verde",
    "Türkiye": "Turkey",
}

def external_elo_team(name: str) -> str:
    name = canonical_team(name)
    return EXTERNAL_ELO_ALIASES.get(name, name)

HOSTS_2026 = {"USA", "Mexico", "Canada"}
KNOCKOUT_ROUNDS = {
    "Round of 32",
    "Round of 16",
    "Quarter-finals",
    "Semi-finals",
    "Third-place match",
    "Final",
}
GROUP_STAGE_ROUNDS = {
    "Group stage",
    "First group stage",
    "Second group stage",
    "Group stage play-off",
    "First round",
    "Second round",
    "Final stage",
}

ELO_K = 32.0
ELO_HOME_ADV = 100.0
ELO_DEFAULT = 1500.0
XG_BLEND = 0.35
POISSON_MAX_GOALS = 10
RECENCY_SCALE_YEARS = 60.0
CV_FIRST_YEAR = 1998
BLEND_GRID = np.arange(0.0, 1.0001, 0.05)


def canonical_team(name: str) -> str:
    if pd.isna(name):
        return name
    name = str(name).strip()
    return TEAM_ALIASES.get(name, name)


def tournament_hosts(year: int, host_country: str) -> set[str]:
    if year == 2026:
        return HOSTS_2026
    return {
        canonical_team(part.strip())
        for part in str(host_country).split(",")
        if part.strip()
    }


def venue_elo_adjustment(home: str, away: str, hosts: set[str]) -> float:
    if home in hosts and away not in hosts:
        return ELO_HOME_ADV
    if away in hosts and home not in hosts:
        return -ELO_HOME_ADV
    return 25.0


def load_rankings(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["team"] = df["team"].map(canonical_team)
    df = df.drop_duplicates("team", keep="first")
    return df.set_index("team")

def load_external_elo(path: Path) -> pd.DataFrame:
    elo = pd.read_csv(path)

    elo["snapshot_date"] = pd.to_datetime(
        elo["snapshot_date"],
        errors="coerce",
    )

    elo = elo.dropna(
        subset=["snapshot_date", "country", "rating"]
    )


    elo = elo.drop_duplicates(
        subset=["country", "snapshot_date"],
        keep="last",
    )

    return elo.sort_values(["country", "snapshot_date"])


def load_world_cups(path: Path) -> pd.DataFrame:
    """Load tournament metadata without using same-edition outcomes as features."""
    df = pd.read_csv(path)
    if "wc_year" in df.columns:
        df = df.rename(columns={
            "wc_year": "Year",
            "host_nation": "Host",
            "total_teams": "Teams",
            "champion": "Champion",
            "goals_per_match": "GoalsPerMatch",
        })
    df["Host"] = df["Host"].astype(str)
    return df.set_index("Year").sort_index()


def normalize_manager(name: object) -> str:
    if pd.isna(name):
        return "unknown"
    return " ".join(str(name).replace("\xa0", " ").split()).casefold()


def load_2026_coaches(path: Path) -> dict[str, str]:
    df = pd.read_csv(path)
    return {canonical_team(r.team): normalize_manager(r.coach_name) for r in df.itertuples()}


def outcome_label(home_score: int, away_score: int) -> int:
    if home_score > away_score:
        return 0
    if home_score == away_score:
        return 1
    return 2


def poisson_outcome_probs(home_lambda: float, away_lambda: float) -> tuple[float, float, float]:
    """Return P(home win), P(draw), P(away win) from independent Poisson goal rates."""
    home_lambda = max(home_lambda, 0.05)
    away_lambda = max(away_lambda, 0.05)
    goals = np.arange(POISSON_MAX_GOALS + 1)
    home_p = poisson.pmf(goals, home_lambda)
    away_p = poisson.pmf(goals, away_lambda)
    matrix = np.outer(home_p, away_p)
    home_win = float(np.tril(matrix, k=-1).sum())
    draw = float(np.trace(matrix))
    away_win = float(np.triu(matrix, k=1).sum())
    total = home_win + draw + away_win
    if total <= 0:
        return 0.33, 0.34, 0.33
    return home_win / total, draw / total, away_win / total


def poisson_predicted_score(home_lambda: float, away_lambda: float) -> tuple[int, int]:
    """Most likely scoreline under independent Poisson rates."""
    home_lambda = max(home_lambda, 0.05)
    away_lambda = max(away_lambda, 0.05)
    goals = np.arange(POISSON_MAX_GOALS + 1)
    home_p = poisson.pmf(goals, home_lambda)
    away_p = poisson.pmf(goals, away_lambda)
    matrix = np.outer(home_p, away_p)
    idx = np.unravel_index(np.argmax(matrix), matrix.shape)
    return int(idx[0]), int(idx[1])


def outcome_consistent_score(
    home_lambda: float,
    away_lambda: float,
    predicted_class: int,
) -> tuple[int, int]:
    """Most likely exact score conditional on the selected 1X2 outcome."""
    home_lambda = max(float(home_lambda), 0.05)
    away_lambda = max(float(away_lambda), 0.05)
    goals = np.arange(POISSON_MAX_GOALS + 1)
    matrix = np.outer(
        poisson.pmf(goals, home_lambda),
        poisson.pmf(goals, away_lambda),
    )
    home_scores, away_scores = np.indices(matrix.shape)
    if predicted_class == 0:
        valid = home_scores > away_scores
    elif predicted_class == 1:
        valid = home_scores == away_scores
    elif predicted_class == 2:
        valid = home_scores < away_scores
    else:
        raise ValueError(f"Invalid outcome class: {predicted_class}")
    constrained = np.where(valid, matrix, -1.0)
    index = np.unravel_index(np.argmax(constrained), constrained.shape)
    return int(index[0]), int(index[1])


def ranking_features(
    team: str,
    rankings: pd.DataFrame | None,
    default_rank: float,
    default_points: float,
) -> tuple[float, float]:
    if rankings is None or team not in rankings.index:
        return default_rank, default_points
    row = rankings.loc[team]
    return float(row["rank"]), float(row["points"])


def h2h_rates(
    history: list[tuple[str, str, int, int]],
    home: str,
    away: str,
) -> tuple[float, float, float]:
    hw = dw = aw = 0
    for h, a, hs, aws in history:
        if h == home and a == away:
            if hs > aws:
                hw += 1
            elif hs == aws:
                dw += 1
            else:
                aw += 1
        elif h == away and a == home:
            if aws > hs:
                hw += 1
            elif hs == aws:
                dw += 1
            else:
                aw += 1
    total = hw + dw + aw
    if total == 0:
        return 0.33, 0.34, 0.33
    return hw / total, dw / total, aw / total


def team_career_stats(
    history: list[tuple[str, str, int, int]],
    team: str,
) -> tuple[float, float, float, int]:
    gf = ga = points = 0.0
    played = 0
    for h, a, hs, aws in history:
        if h == team:
            gf += hs
            ga += aws
            points += 3 if hs > aws else 1 if hs == aws else 0
            played += 1
        elif a == team:
            gf += aws
            ga += hs
            points += 3 if aws > hs else 1 if hs == aws else 0
            played += 1
    if played == 0:
        return 0.45, 1.2, 1.2, 0
    return points / (3 * played), gf / played, ga / played, played


def team_tournament_form(
    history: list[tuple[str, str, int, int, int]],
    team: str,
    year: int,
) -> tuple[float, float, int]:
    gf = ga = 0.0
    played = 0
    for h, a, hs, aws, match_year in history:
        if match_year != year:
            continue
        if h == team:
            gf += hs
            ga += aws
            played += 1
        elif a == team:
            gf += aws
            ga += hs
            played += 1
    if played == 0:
        return 1.2, 1.2, 0
    return gf / played, ga / played, played


class ExternalEloLookup:
    def __init__(self, elo: pd.DataFrame) -> None:
        self.lookup = {
            country: group.sort_values("snapshot_date").reset_index(drop=True)
            for country, group in elo.groupby("country")
        }

        self.default_rating = float(elo["rating"].median())
        self.default_rank = float(elo["rank"].median())
        self.default_average = float(elo["rating_avg"].median())
        self.default_rating_max = float(elo["rating_max"].median())
        self.default_rating_min = float(elo["rating_min"].median())

    def get_before(
        self,
        team: str,
        match_date: pd.Timestamp,
    ) -> dict[str, float]:
        team = external_elo_team(team)
        history = self.lookup.get(team)

        if history is None:
            return {
                "rating": self.default_rating,
                "rank": self.default_rank,
                "rating_avg": self.default_average,
                "rating_max": self.default_rating_max,
                "rating_min": self.default_rating_min,
                "matches_total": 0.0,
                "wins": 0.0,
                "draws": 0.0,
                "goals_for": 0.0,
                "goals_against": 0.0,
                "available": 0.0,
            }

        valid = history[
            history["snapshot_date"] < match_date
        ]

        if valid.empty:
            return {
                "rating": self.default_rating,
                "rank": self.default_rank,
                "rating_avg": self.default_average,
                "rating_max": self.default_rating_max,
                "rating_min": self.default_rating_min,
                "matches_total": 0.0,
                "wins": 0.0,
                "draws": 0.0,
                "goals_for": 0.0,
                "goals_against": 0.0,
                "available": 0.0,
            }

        row = valid.iloc[-1]

        return {
            "rating": float(row["rating"]),
            "rank": float(row["rank"]),
            "rating_avg": float(row["rating_avg"]),
            "rating_max": float(row["rating_max"]),
            "rating_min": float(row["rating_min"]),
            "matches_total": float(row["matches_total"]),
            "wins": float(row["wins"]),
            "draws": float(row["draws"]),
            "goals_for": float(row["goals_for"]),
            "goals_against": float(row["goals_against"]),
            "available": 1.0,
        }

class MatchFeatureBuilder:
    """Incrementally builds match features in one chronological pass."""

    def __init__(
        self,
        rankings: pd.DataFrame,
        world_cups: pd.DataFrame,
        default_rank: float,
        default_points: float,
        external_elo: ExternalEloLookup,
        ranking_year_cutoff: int = 2000,
    ) -> None:
        self.rankings = rankings
        self.world_cups = world_cups
        self.default_rank = default_rank
        self.default_points = default_points
        self.external_elo = external_elo
        self.ranking_year_cutoff = ranking_year_cutoff
        self.reset()

    def reset(self) -> None:
        self.elo: dict[str, float] = {}
        self.xg_for: dict[str, float] = {}
        self.xg_against: dict[str, float] = {}
        self.history: list[tuple[str, str, int, int]] = []
        self.year_history: list[tuple[str, str, int, int, int]] = []
        self.manager_history: dict[str, list[tuple[float, int, int, int, float]]] = {}

    def _rankings_for_year(self, year: int) -> pd.DataFrame | None:
        return self.rankings if year >= self.ranking_year_cutoff else None

    def _update_state(
        self,
        home: str,
        away: str,
        home_score: int,
        away_score: int,
        home_xg: float | None,
        away_xg: float | None,
        venue_adjustment: float,
    ) -> None:
        rh = self.elo.get(home, ELO_DEFAULT)
        ra = self.elo.get(away, ELO_DEFAULT)
        dr = (rh + venue_adjustment) - ra
        expected_home = 1.0 / (1.0 + 10 ** (-dr / 400.0))

        if home_score > away_score:
            actual_home = 1.0
        elif home_score < away_score:
            actual_home = 0.0
        else:
            actual_home = 0.5

        self.elo[home] = rh + ELO_K * (actual_home - expected_home)
        self.elo[away] = ra + ELO_K * ((1.0 - actual_home) - (1.0 - expected_home))

        if home_xg is not None and away_xg is not None:
            self.xg_for[home] = XG_BLEND * home_xg + (1 - XG_BLEND) * self.xg_for.get(home, 1.2)
            self.xg_against[home] = XG_BLEND * away_xg + (1 - XG_BLEND) * self.xg_against.get(home, 1.2)
            self.xg_for[away] = XG_BLEND * away_xg + (1 - XG_BLEND) * self.xg_for.get(away, 1.2)
            self.xg_against[away] = XG_BLEND * home_xg + (1 - XG_BLEND) * self.xg_against.get(away, 1.2)

    def build_row(
        self,
        home: str,
        away: str,
        year: int,
        match_date: pd.Timestamp,
        round_name: str,
        host_country: str,
        home_manager: object = None,
        away_manager: object = None,
    ) -> dict[str, float]:
        home = canonical_team(home)
        away = canonical_team(away)
        hosts = tournament_hosts(year, host_country)
        venue_adjustment = venue_elo_adjustment(home, away, hosts)

        home_elo = self.elo.get(home, ELO_DEFAULT)
        away_elo = self.elo.get(away, ELO_DEFAULT)
        elo_diff = home_elo - away_elo
        elo_prob = 1.0 / (
            1.0 + 10 ** (-((home_elo + venue_adjustment) - away_elo) / 400.0)
        )

        rankings = self._rankings_for_year(year)
        h_rank, h_pts = ranking_features(home, rankings, self.default_rank, self.default_points)
        a_rank, a_pts = ranking_features(away, rankings, self.default_rank, self.default_points)

        h_ppg, h_gf, h_ga, h_played = team_career_stats(self.history, home)
        a_ppg, a_gf, a_ga, a_played = team_career_stats(self.history, away)
        h_tgf, h_tga, h_tn = team_tournament_form(self.year_history, home, year)
        a_tgf, a_tga, a_tn = team_tournament_form(self.year_history, away, year)
        h_hw, h_dr, h_aw = h2h_rates(self.history, home, away)

        hxg = self.xg_for.get(home, 1.2)
        axg = self.xg_for.get(away, 1.2)
        hxga = self.xg_against.get(home, 1.2)
        axga = self.xg_against.get(away, 1.2)

        teams_in_tournament = 32.0
        if year in self.world_cups.index:
            teams_in_tournament = float(self.world_cups.loc[year, "Teams"])

        external_home = self.external_elo.get_before(
            home,
            match_date,
        )

        external_away = self.external_elo.get_before(
            away,
            match_date,
        )

        external_pair_available = (
            external_home["available"] * external_away["available"]
        )
        external_diff = (
            external_home["rating"] - external_away["rating"]
        ) * external_pair_available

        external_probability = 1.0 / (
            1.0 + 10.0 ** (-(external_diff + venue_adjustment) / 400.0)
        )

        def external_form(row: dict[str, float]) -> tuple[float, float, float, float, float]:
            matches = max(row["matches_total"], 1.0)
            return (
                row["rating"] - row["rating_avg"],
                row["rating_max"] - row["rating_min"],
                row["wins"] / matches,
                (row["goals_for"] - row["goals_against"]) / matches,
                row["draws"] / matches,
            )

        external_home_form = external_form(external_home)
        external_away_form = external_form(external_away)

        def manager_stats(manager: object) -> tuple[float, float, float, float, float, float]:
            history = self.manager_history.get(normalize_manager(manager), [])
            if not history:
                return 0.0, 0.45, 1.2, 1.2, 0.0, 0.0
            n = float(len(history))
            return (
                n,
                sum(x[0] for x in history) / n,
                sum(x[1] for x in history) / n,
                sum(x[2] for x in history) / n,
                float(len({x[3] for x in history})),
                sum(x[4] for x in history),
            )

        hm = manager_stats(home_manager)
        am = manager_stats(away_manager)
        prior_home_titles = 0.0
        prior_away_titles = 0.0
        if "Champion" in self.world_cups.columns:
            earlier = self.world_cups[self.world_cups.index < year]["Champion"].map(canonical_team)
            prior_home_titles = float((earlier == home).sum())
            prior_away_titles = float((earlier == away).sum())

        return {
            "elo_diff": elo_diff,
            "elo_prob": elo_prob,
            "home_elo": home_elo,
            "away_elo": away_elo,
            "rank_diff": a_rank - h_rank,
            "points_diff": h_pts - a_pts,
            "home_rank": h_rank,
            "away_rank": a_rank,
            "home_points": h_pts,
            "away_points": a_pts,
            "home_ppg": h_ppg,
            "away_ppg": a_ppg,
            "ppg_diff": h_ppg - a_ppg,
            "career_gf_diff": h_gf - a_gf,
            "career_ga_diff": h_ga - a_ga,
            "h2h_home_win_rate": h_hw,
            "h2h_draw_rate": h_dr,
            "h2h_away_win_rate": h_aw,
            "home_tourn_gf": h_tgf,
            "home_tourn_ga": h_tga,
            "away_tourn_gf": a_tgf,
            "away_tourn_ga": a_tga,
            "home_matches_played": float(h_tn),
            "away_matches_played": float(a_tn),
            "home_career_matches": float(h_played),
            "away_career_matches": float(a_played),
            "home_xg_for": hxg,
            "away_xg_for": axg,
            "home_xg_against": hxga,
            "away_xg_against": axga,
            "xg_for_diff": hxg - axg,
            "xg_against_diff": hxga - axga,
            "is_knockout": float(round_name in KNOCKOUT_ROUNDS),
            "home_is_host": float(home in hosts),
            "away_is_host": float(away in hosts),
            "teams_in_tournament": teams_in_tournament,
            "year_normalized": (year - 1930) / 100.0,
            "external_elo_diff": external_diff,
            "external_elo_probability": external_probability,
            "external_rank_diff": (
                external_away["rank"] - external_home["rank"]
            ) * external_pair_available,
            "external_rating_average_diff": (
                external_home["rating_avg"] - external_away["rating_avg"]
            ) * external_pair_available,
            "external_elo_available": external_pair_available,
            "external_rating_momentum_diff": (
                external_home_form[0] - external_away_form[0]
            ) * external_pair_available,
            "external_rating_range_diff": (
                external_home_form[1] - external_away_form[1]
            ) * external_pair_available,
            "external_rating_max_diff": (
                external_home["rating_max"] - external_away["rating_max"]
            ) * external_pair_available,
            "external_rating_min_diff": (
                external_home["rating_min"] - external_away["rating_min"]
            ) * external_pair_available,
            "external_win_rate_diff": (
                external_home_form[2] - external_away_form[2]
            ) * external_pair_available,
            "external_goal_diff_pg_diff": (
                external_home_form[3] - external_away_form[3]
            ) * external_pair_available,
            "external_draw_rate_diff": (
                external_home_form[4] - external_away_form[4]
            ) * external_pair_available,
            "manager_matches_diff": hm[0] - am[0],
            "manager_win_rate_diff": hm[1] - am[1],
            "manager_gf_diff": hm[2] - am[2],
            "manager_ga_diff": hm[3] - am[3],
            "manager_editions_diff": hm[4] - am[4],
            "manager_knockout_matches_diff": hm[5] - am[5],
            "prior_titles_diff": prior_home_titles - prior_away_titles,
        }

    def observe(
        self,
        home: str,
        away: str,
        year: int,
        home_score: int,
        away_score: int,
        home_xg: float | None,
        away_xg: float | None,
        home_manager: object = None,
        away_manager: object = None,
        round_name: str = "",
        host_country: str = "",
    ) -> None:
        home = canonical_team(home)
        away = canonical_team(away)
        hosts = tournament_hosts(year, host_country)
        adjustment = venue_elo_adjustment(home, away, hosts)
        self.history.append((home, away, home_score, away_score))
        self.year_history.append((home, away, home_score, away_score, year))
        self._update_state(
            home, away, home_score, away_score, home_xg, away_xg, adjustment
        )
        hm = normalize_manager(home_manager)
        am = normalize_manager(away_manager)
        is_ko = float(round_name in KNOCKOUT_ROUNDS)
        home_result = 1.0 if home_score > away_score else 0.5 if home_score == away_score else 0.0
        away_result = 1.0 - home_result if home_score != away_score else 0.5
        self.manager_history.setdefault(hm, []).append((home_result, home_score, away_score, year, is_ko))
        self.manager_history.setdefault(am, []).append((away_result, away_score, home_score, year, is_ko))


FEATURE_COLUMNS = [
    "elo_diff",
    "elo_prob",
    "home_elo",
    "away_elo",
    "home_ppg",
    "away_ppg",
    "ppg_diff",
    "career_gf_diff",
    "career_ga_diff",
    "h2h_home_win_rate",
    "h2h_draw_rate",
    "h2h_away_win_rate",
    "home_career_matches",
    "away_career_matches",
    "is_knockout",
    "home_is_host",
    "away_is_host",
    "teams_in_tournament",
    "year_normalized",
    "external_elo_diff",
    "external_elo_probability",
    "external_rank_diff",
    "external_rating_average_diff",
    "external_elo_available",
    "external_rating_momentum_diff",
    "external_rating_range_diff",
    "external_rating_max_diff",
    "external_rating_min_diff",
    "external_win_rate_diff",
    "external_goal_diff_pg_diff",
    "external_draw_rate_diff",
    "manager_matches_diff",
    "manager_win_rate_diff",
    "manager_gf_diff",
    "manager_ga_diff",
    "manager_editions_diff",
    "manager_knockout_matches_diff",
    "prior_titles_diff",
]


def prepare_training_data(
    matches: pd.DataFrame,
    rankings: pd.DataFrame,
    world_cups: pd.DataFrame,
    external_elo: ExternalEloLookup,
) -> tuple[
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
    pd.Series,
    pd.Series,
    pd.Series,
]:
    """Build pre-tournament features without using results from the same edition."""
    matches = matches.copy()
    matches["Date"] = pd.to_datetime(matches["Date"], errors="coerce")
    matches = matches.sort_values(["Year", "Date"], na_position="last").reset_index(drop=True)

    default_rank = float(rankings["rank"].median())
    default_points = float(rankings["points"].median())
    builder = MatchFeatureBuilder(
        rankings, world_cups, default_rank, default_points, external_elo
    )

    rows: list[dict[str, float]] = []
    outcomes: list[int] = []
    home_goals: list[int] = []
    away_goals: list[int] = []
    years: list[int] = []
    rounds: list[str] = []

    for year, tournament in matches.groupby("Year", sort=True):
        # Build every match in the edition from state available before the edition.
        for row in tournament.itertuples():
            rows.append(
                builder.build_row(
                    home=row.home_team,
                    away=row.away_team,
                    year=int(row.Year),
                    match_date=pd.to_datetime(row.Date),
                    round_name=row.Round,
                    host_country=str(row.Host),
                    home_manager=row.home_manager,
                    away_manager=row.away_manager,
                )
            )
            hs, aws = int(row.home_score), int(row.away_score)
            home_goals.append(hs)
            away_goals.append(aws)
            outcomes.append(outcome_label(hs, aws))
            years.append(int(row.Year))
            rounds.append(str(row.Round))

        # Only after all feature rows are frozen do results update future editions.
        for row in tournament.itertuples():
            hxg = float(row.home_xg) if pd.notna(row.home_xg) else None
            axg = float(row.away_xg) if pd.notna(row.away_xg) else None
            builder.observe(
                row.home_team,
                row.away_team,
                int(row.Year),
                int(row.home_score),
                int(row.away_score),
                hxg,
                axg,
                row.home_manager,
                row.away_manager,
                row.Round,
                str(row.Host),
            )

    X = pd.DataFrame(rows)[FEATURE_COLUMNS]
    year_series = pd.Series(years, name="year", dtype=int)
    sample_weight = np.exp(
        (year_series.to_numpy(dtype=float) - 1930.0) / RECENCY_SCALE_YEARS
    )
    return (
        X,
        pd.Series(outcomes, name="outcome"),
        pd.Series(home_goals, name="home_goals"),
        pd.Series(away_goals, name="away_goals"),
        pd.Series(sample_weight, name="sample_weight"),
        year_series,
        pd.Series(rounds, name="round"),
    )

def make_goal_regressor(random_state: int) -> Pipeline:
    return Pipeline(
        [
            (
                "model",
                GradientBoostingRegressor(
                    n_estimators=300,
                    max_depth=2,
                    min_samples_leaf=30,
                    learning_rate=0.02,
                    subsample=0.85,
                    random_state=random_state,
                ),
            ),
        ]
    )

def make_outcome_classifier(random_state: int = 44) -> Pipeline:
    """Directly predicts home win/draw/away win probabilities."""
    return Pipeline(
        [
            (
                "model",
                GradientBoostingClassifier(
                    n_estimators=100,
                    max_depth=1,
                    min_samples_leaf=20,
                    learning_rate=0.04,
                    subsample=0.90,
                    random_state=random_state,
                ),
            ),
        ]
    )


def aligned_classifier_probs(
    model: Pipeline,
    X: pd.DataFrame,
) -> np.ndarray:
    raw = model.predict_proba(X)
    aligned = np.zeros((len(X), 3), dtype=float)

    classes = model.named_steps["model"].classes_

    for column, class_label in enumerate(classes):
        aligned[:, int(class_label)] = raw[:, column]

    return aligned

def fit_fold_models(
    X_train: pd.DataFrame,
    y_outcome_train: pd.Series,
    y_home_train: pd.Series,
    y_away_train: pd.Series,
    sample_weight_train: pd.Series,
) -> tuple[Pipeline, Pipeline, Pipeline]:
    home_reg = make_goal_regressor(42)
    away_reg = make_goal_regressor(43)
    outcome_clf = make_outcome_classifier(44)

    home_reg.fit(
        X_train,
        y_home_train,
        model__sample_weight=sample_weight_train,
    )
    away_reg.fit(
        X_train,
        y_away_train,
        model__sample_weight=sample_weight_train,
    )

    class_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_outcome_train,
    )
    outcome_clf.fit(
        X_train,
        y_outcome_train,
        model__sample_weight=(
            sample_weight_train.to_numpy() * class_weights
        ),
    )
    return home_reg, away_reg, outcome_clf


def model_probability_components(
    home_reg: Pipeline,
    away_reg: Pipeline,
    outcome_clf: Pipeline,
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    home_lambda = np.clip(home_reg.predict(X), 0.05, None)
    away_lambda = np.clip(away_reg.predict(X), 0.05, None)
    poisson_probs = np.array(
        [
            poisson_outcome_probs(home_goals, away_goals)
            for home_goals, away_goals in zip(
                home_lambda,
                away_lambda,
                strict=True,
            )
        ]
    )
    classifier_probs = aligned_classifier_probs(outcome_clf, X)
    return home_lambda, away_lambda, poisson_probs, classifier_probs


def select_outcome_blend(
    poisson_probs: np.ndarray,
    classifier_probs: np.ndarray,
    y_true: np.ndarray,
) -> tuple[float, float, float]:
    """Choose the blend with maximum accuracy; break ties by log loss."""
    best: tuple[float, float, float] | None = None
    for blend in BLEND_GRID:
        probabilities = (
            (1.0 - blend) * poisson_probs
            + blend * classifier_probs
        )
        accuracy = accuracy_score(y_true, np.argmax(probabilities, axis=1))
        loss = log_loss(y_true, probabilities, labels=[0, 1, 2])
        candidate = (float(accuracy), -float(loss), float(blend))
        if best is None or candidate > best:
            best = candidate
    assert best is not None
    return best[2], best[0], -best[1]


def evaluate_tournament_model(
    X: pd.DataFrame,
    y_outcome: pd.Series,
    y_home: pd.Series,
    y_away: pd.Series,
    sample_weight: pd.Series,
    years: pd.Series,
    rounds: pd.Series,
) -> tuple[dict[str, float], float]:
    """Walk forward by complete World Cup editions and preserve 2022 as holdout."""
    tournament_years = sorted(
        int(year)
        for year in years.unique()
        if int(year) >= CV_FIRST_YEAR
    )
    if len(tournament_years) < 2:
        raise ValueError("At least two modern tournaments are required for validation.")

    holdout_year = tournament_years[-1]
    poisson_oof = np.full((len(X), 3), np.nan, dtype=float)
    classifier_oof = np.full((len(X), 3), np.nan, dtype=float)

    for test_year in tournament_years:
        train_idx = np.flatnonzero(years.to_numpy() < test_year)
        test_idx = np.flatnonzero(years.to_numpy() == test_year)
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue

        home_reg, away_reg, outcome_clf = fit_fold_models(
            X.iloc[train_idx],
            y_outcome.iloc[train_idx],
            y_home.iloc[train_idx],
            y_away.iloc[train_idx],
            sample_weight.iloc[train_idx],
        )
        _, _, poisson_probs, classifier_probs = model_probability_components(
            home_reg,
            away_reg,
            outcome_clf,
            X.iloc[test_idx],
        )
        poisson_oof[test_idx] = poisson_probs
        classifier_oof[test_idx] = classifier_probs

    valid = ~np.isnan(poisson_oof).any(axis=1)
    selection_mask = valid & (years.to_numpy() < holdout_year)
    holdout_mask = valid & (years.to_numpy() == holdout_year)

    blend, selection_accuracy, selection_log_loss = select_outcome_blend(
        poisson_oof[selection_mask],
        classifier_oof[selection_mask],
        y_outcome.to_numpy()[selection_mask],
    )

    oof_probs = (
        (1.0 - blend) * poisson_oof[valid]
        + blend * classifier_oof[valid]
    )
    oof_true = y_outcome.to_numpy()[valid]
    oof_predictions = np.argmax(oof_probs, axis=1)

    metrics: dict[str, float] = {
        "selected_outcome_blend": blend,
        "selection_cv_accuracy": selection_accuracy,
        "selection_cv_log_loss": selection_log_loss,
        "walk_forward_accuracy": float(
            accuracy_score(oof_true, oof_predictions)
        ),
        "walk_forward_balanced_accuracy": float(
            balanced_accuracy_score(oof_true, oof_predictions)
        ),
        "walk_forward_macro_f1": float(
            f1_score(oof_true, oof_predictions, average="macro")
        ),
        "walk_forward_log_loss": float(
            log_loss(oof_true, oof_probs, labels=[0, 1, 2])
        ),
    }

    if holdout_mask.any():
        holdout_probs = (
            (1.0 - blend) * poisson_oof[holdout_mask]
            + blend * classifier_oof[holdout_mask]
        )
        holdout_true = y_outcome.to_numpy()[holdout_mask]
        holdout_predictions = np.argmax(holdout_probs, axis=1)
        metrics[f"holdout_{holdout_year}_accuracy"] = float(
            accuracy_score(holdout_true, holdout_predictions)
        )
        metrics[f"holdout_{holdout_year}_log_loss"] = float(
            log_loss(holdout_true, holdout_probs, labels=[0, 1, 2])
        )
        holdout_group_mask = holdout_mask & rounds.isin(GROUP_STAGE_ROUNDS).to_numpy()
        if holdout_group_mask.any():
            group_probs = (
                (1.0 - blend) * poisson_oof[holdout_group_mask]
                + blend * classifier_oof[holdout_group_mask]
            )
            group_true = y_outcome.to_numpy()[holdout_group_mask]
            metrics[f"holdout_{holdout_year}_group_accuracy"] = float(
                accuracy_score(group_true, np.argmax(group_probs, axis=1))
            )
            metrics[f"holdout_{holdout_year}_group_log_loss"] = float(
                log_loss(group_true, group_probs, labels=[0, 1, 2])
            )

    baseline_predictions = np.full(
        int(valid.sum()),
        int(y_outcome[years < holdout_year].value_counts().idxmax()),
    )
    metrics["walk_forward_majority_baseline"] = float(
        accuracy_score(oof_true, baseline_predictions)
    )
    return metrics, blend


def train_models(
    X: pd.DataFrame,
    y_outcome: pd.Series,
    y_home: pd.Series,
    y_away: pd.Series,
    sample_weight: pd.Series,
    years: pd.Series,
    rounds: pd.Series,
) -> tuple[Pipeline, Pipeline, Pipeline, float, dict[str, float]]:
    metrics, outcome_blend = evaluate_tournament_model(
        X,
        y_outcome,
        y_home,
        y_away,
        sample_weight,
        years,
        rounds,
    )

    home_reg, away_reg, outcome_clf = fit_fold_models(
        X,
        y_outcome,
        y_home,
        y_away,
        sample_weight,
    )

    home_pred, away_pred, poisson_probs, classifier_probs = (
        model_probability_components(
            home_reg,
            away_reg,
            outcome_clf,
            X,
        )
    )
    final_probs = (
        (1.0 - outcome_blend) * poisson_probs
        + outcome_blend * classifier_probs
    )
    metrics["train_mae_home_goals"] = float(
        np.mean(np.abs(home_pred - y_home.to_numpy()))
    )
    metrics["train_mae_away_goals"] = float(
        np.mean(np.abs(away_pred - y_away.to_numpy()))
    )
    metrics["train_outcome_accuracy"] = float(
        accuracy_score(y_outcome, np.argmax(final_probs, axis=1))
    )

    return home_reg, away_reg, outcome_clf, outcome_blend, metrics

def build_prediction_features(
    schedule: pd.DataFrame,
    historical: pd.DataFrame,
    rankings: pd.DataFrame,
    world_cups: pd.DataFrame,
    external_elo: ExternalEloLookup,
    coaches_2026: dict[str, str],
) -> pd.DataFrame:
    default_rank = float(rankings["rank"].median())
    default_points = float(rankings["points"].median())
    builder = MatchFeatureBuilder(
        rankings,
        world_cups,
        default_rank,
        default_points,
        external_elo,
    )

    historical = historical.sort_values(["Year", "Date"], na_position="last")
    for row in historical.itertuples():
        hxg = float(row.home_xg) if pd.notna(row.home_xg) else None
        axg = float(row.away_xg) if pd.notna(row.away_xg) else None
        builder.observe(
            row.home_team,
            row.away_team,
            int(row.Year),
            int(row.home_score),
            int(row.away_score),
            hxg,
            axg,
            row.home_manager,
            row.away_manager,
            row.Round,
            str(row.Host),
        )

    rows = []
    for row in schedule.itertuples():
        feat = builder.build_row(
            home=row.home_team,
            away=row.away_team,
            year=2026,
            match_date=pd.to_datetime(row.Date),
            round_name=row.Round,
            host_country="USA,Mexico,Canada",
            home_manager=coaches_2026.get(canonical_team(row.home_team), "unknown"),
            away_manager=coaches_2026.get(canonical_team(row.away_team), "unknown"),
        )
        rows.append(
            {
                "Date": row.Date,
                "Round": row.Round,
                "home_team": row.home_team,
                "away_team": row.away_team,
                **feat,
            }
        )
    return pd.DataFrame(rows)


def predict_2026(
    schedule: pd.DataFrame,
    historical: pd.DataFrame,
    rankings_2026: pd.DataFrame,
    world_cups: pd.DataFrame,
    home_reg: Pipeline,
    away_reg: Pipeline,
    outcome_clf: Pipeline,
    outcome_blend: float,
    external_elo: ExternalEloLookup,
    coaches_2026: dict[str, str],
) -> pd.DataFrame:
    feat_df = build_prediction_features(
        schedule,
        historical,
        rankings_2026,
        world_cups,
        external_elo,
        coaches_2026,
    )
    X = feat_df[FEATURE_COLUMNS]

    home_lambda, away_lambda, poisson_probs, classifier_probs = (
        model_probability_components(
            home_reg,
            away_reg,
            outcome_clf,
            X,
        )
    )
    final_probs = (
        (1.0 - outcome_blend) * poisson_probs
        + outcome_blend * classifier_probs
    )

    results = feat_df[["Date", "Round", "home_team", "away_team"]].copy()
    pred_home: list[int] = []
    pred_away: list[int] = []
    winners: list[str] = []

    for i, (lh, la) in enumerate(zip(home_lambda, away_lambda, strict=True)):
        predicted_class = int(np.argmax(final_probs[i]))
        hs, aws = outcome_consistent_score(lh, la, predicted_class)
        pred_home.append(hs)
        pred_away.append(aws)
        if predicted_class == 0:
            winners.append(str(feat_df.loc[i, "home_team"]))
        elif predicted_class == 1:
            winners.append("Draw")
        else:
            winners.append(str(feat_df.loc[i, "away_team"]))

    results["pred_home_score"] = pred_home
    results["pred_away_score"] = pred_away
    results["pred_scoreline"] = [
        f"{h}-{a}" for h, a in zip(pred_home, pred_away, strict=True)
    ]
    results["pred_winner"] = winners
    results["prob_home_win"] = np.round(final_probs[:, 0], 3)
    results["prob_draw"] = np.round(final_probs[:, 1], 3)
    results["prob_away_win"] = np.round(final_probs[:, 2], 3)
    results["outcome_blend"] = round(float(outcome_blend), 3)
    results["expected_home_goals"] = np.round(home_lambda, 2)
    results["expected_away_goals"] = np.round(away_lambda, 2)
    results["home_elo"] = feat_df["home_elo"].round(1)
    results["away_elo"] = feat_df["away_elo"].round(1)
    results["home_fifa_rank"] = feat_df["home_rank"].astype(int)
    results["away_fifa_rank"] = feat_df["away_rank"].astype(int)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WC model and predict 2026 fixtures.")
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR / "predictions_2026.csv",
        help="Path for 2026 prediction output CSV",
    )
    args = parser.parse_args()

    matches = pd.read_csv(DATA_DIR / "matches_1930_2022.csv")
    schedule = pd.read_csv(DATA_DIR / "schedule_2026.csv")
    rankings_2022 = load_rankings(DATA_DIR / "fifa_ranking_20221006.csv")
    rankings_2026 = load_rankings(DATA_DIR / "fifa_ranking_20260608.csv")
    world_cups = load_world_cups(DATA_DIR / "wc_tournaments.csv")
    coaches_2026 = load_2026_coaches(DATA_DIR / "wc_coaches_2026.csv")

    external_elo_df = load_external_elo(
    DATA_DIR / "elo_ratings_wc2026.csv"
    )

    external_elo_lookup = ExternalEloLookup(
        external_elo_df
    )

    print(f"Loaded {len(matches)} historical matches and {len(schedule)} scheduled 2026 fixtures.")

    (
        X,
        y_outcome,
        y_home,
        y_away,
        sample_weight,
        years,
        rounds,
    ) = prepare_training_data(
        matches,
        rankings_2022,
        world_cups,
        external_elo_lookup,
    )
    home_reg, away_reg, outcome_clf, outcome_blend, metrics = train_models(
        X,
        y_outcome,
        y_home,
        y_away,
        sample_weight,
        years,
        rounds,
    )

    print("\nTraining metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")

    predictions = predict_2026(
        schedule,
        matches,
        rankings_2026,
        world_cups,
        home_reg,
        away_reg,
        outcome_clf,
        outcome_blend,
        external_elo_lookup,
        coaches_2026,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(f"\nSaved {len(predictions)} predictions to {args.output}")

    print("\nSample predictions (first 10 fixtures):")
    display_cols = [
        "Date",
        "home_team",
        "away_team",
        "pred_scoreline",
        "pred_winner",
        "prob_home_win",
        "prob_draw",
        "prob_away_win",
    ]
    print(predictions[display_cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()

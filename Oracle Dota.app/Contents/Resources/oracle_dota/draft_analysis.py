from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean
from typing import Any

from .features import clamp
from .hero_knowledge_base import HeroKnowledge, HeroKnowledgeBase, default_hero_knowledge_base
from .models import PlayerHeroPick

ROLES = ("carry", "mid", "offlane", "support", "hard_support")


@dataclass(frozen=True)
class DraftHero:
    name: str
    hero_id: int | None = None
    role: str | None = None
    player: PlayerHeroPick | None = None


@dataclass(frozen=True)
class DraftState:
    radiant_picks: list[DraftHero]
    dire_picks: list[DraftHero]
    radiant_bans: list[str] = field(default_factory=list)
    dire_bans: list[str] = field(default_factory=list)
    pick_order: list[str] = field(default_factory=list)
    ban_order: list[str] = field(default_factory=list)
    draft_stage: str = "unknown"
    known_roles: dict[str, str] = field(default_factory=dict)
    possible_roles: dict[str, list[str]] = field(default_factory=dict)
    flex_picks: list[str] = field(default_factory=list)
    missing_roles: dict[str, list[str]] = field(default_factory=dict)
    side_assignment: str = "known"
    warnings: list[str] = field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        return len(self.radiant_picks) == 5 and len(self.dire_picks) == 5

    @classmethod
    def from_names(
        cls,
        radiant_names: list[str],
        dire_names: list[str],
        radiant_bans: list[str] | None = None,
        dire_bans: list[str] | None = None,
        side_assignment: str = "known",
        kb: HeroKnowledgeBase | None = None,
    ) -> "DraftState":
        kb = kb or default_hero_knowledge_base()
        warnings: list[str] = []
        radiant = [DraftHero(name=name) for name in radiant_names if name]
        dire = [DraftHero(name=name) for name in dire_names if name]
        possible: dict[str, list[str]] = {}
        known: dict[str, str] = {}
        flex: list[str] = []
        missing_kb: list[str] = []
        for hero in [*radiant, *dire]:
            knowledge, _hero_warnings = kb.get(hero.name, hero.hero_id)
            if not knowledge.known:
                missing_kb.append(hero.name)
            roles = list(knowledge.possible_roles or ROLES)
            possible[hero.name] = roles
            if hero.role:
                known[hero.name] = hero.role
            elif len(roles) > 1:
                flex.append(hero.name)
        # Сворачиваем пер-геройный спам в одну мягкую пометку: это влияет только
        # на детализацию драфтового разбора, а не на саму вероятность победы.
        if missing_kb:
            warnings.append(
                f"Драфтовый разбор по героям {', '.join(missing_kb)} упрощён (нет в базе знаний героев); "
                "на вероятность победы это не влияет — она считается обученной моделью."
            )
        missing = {
            "radiant": _missing_roles(radiant, kb),
            "dire": _missing_roles(dire, kb),
        }
        if side_assignment != "known":
            warnings.append("Сторона драфта неизвестна: уверенность драфтового анализа снижена.")
        return cls(
            radiant_picks=radiant,
            dire_picks=dire,
            radiant_bans=radiant_bans or [],
            dire_bans=dire_bans or [],
            pick_order=[hero.name for hero in [*radiant, *dire]],
            ban_order=[*(radiant_bans or []), *(dire_bans or [])],
            draft_stage="complete" if len(radiant) == 5 and len(dire) == 5 else "in_progress",
            known_roles=known,
            possible_roles=possible,
            flex_picks=flex,
            missing_roles=missing,
            side_assignment=side_assignment,
            warnings=warnings,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "radiant_picks": [hero.name for hero in self.radiant_picks],
            "dire_picks": [hero.name for hero in self.dire_picks],
            "radiant_bans": self.radiant_bans,
            "dire_bans": self.dire_bans,
            "pick_order": self.pick_order,
            "ban_order": self.ban_order,
            "draft_stage": self.draft_stage,
            "is_complete": self.is_complete,
            "known_roles": self.known_roles,
            "possible_roles": self.possible_roles,
            "flex_picks": self.flex_picks,
            "missing_roles": self.missing_roles,
            "side_assignment": self.side_assignment,
            "warnings": self.warnings,
        }


@dataclass(frozen=True)
class HeroStatsByPatch:
    hero_id: int
    patch: str
    role: str
    games: int
    winrate: float
    pickrate: float
    banrate: float
    contest_rate: float
    avg_duration: float
    minute_bucket_performance: dict[str, float]
    league_tier: str | None
    generated_until_start_time: int | None


@dataclass(frozen=True)
class PlayerHeroComfort:
    account_id: int | None
    player_name: str
    hero_id: int | None
    role: str | None
    games: int
    winrate: float
    last_played: int | None
    patch_games: int
    opponent_adjusted_score: float
    confidence: float

    @property
    def score(self) -> float:
        sample = clamp(self.games / 20, 0.0, 1.0)
        patch = clamp(self.patch_games / 8, 0.0, 1.0)
        return clamp((self.winrate * 0.55 + self.opponent_adjusted_score * 0.25 + patch * 0.20) * (0.55 + sample * 0.45), 0.0, 1.0)


@dataclass(frozen=True)
class TeamHeroComfort:
    team_id: int | None
    hero_id: int | None
    role: str | None
    games: int
    winrate: float
    typical_combos: list[str]
    average_tempo: float
    confidence: float

    @property
    def score(self) -> float:
        sample = clamp(self.games / 15, 0.0, 1.0)
        return clamp((self.winrate * 0.58 + self.average_tempo * 0.22 + sample * 0.20) * (0.50 + self.confidence * 0.50), 0.0, 1.0)


@dataclass(frozen=True)
class LaneMatchupResult:
    safe_lane_result: dict[str, Any]
    offlane_result: dict[str, Any]
    mid_result: dict[str, Any]
    lane_score_radiant: float
    lane_score_dire: float
    lane_delta: float
    lane_warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


@dataclass(frozen=True)
class HeroSynergyResult:
    synergy_score_team_a: float
    synergy_score_team_b: float
    synergy_delta: float
    main_synergies: list[str]
    anti_synergies: list[str]
    synergy_warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


@dataclass(frozen=True)
class CounterpickResult:
    counter_score_team_a: float
    counter_score_team_b: float
    counter_delta: float
    key_counters: list[str]
    unanswered_threats: list[str]
    counter_warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


@dataclass(frozen=True)
class WinConditionResult:
    team_a_win_condition: str
    team_b_win_condition: str
    team_a_failure_condition: str
    team_b_failure_condition: str
    timing_windows: list[str]
    win_condition_score: float
    win_condition_warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


class LaneMatchupAnalyzer:
    def __init__(self, kb: HeroKnowledgeBase | None = None) -> None:
        self.kb = kb or default_hero_knowledge_base()

    def analyze(self, draft: DraftState) -> LaneMatchupResult:
        radiant = _role_map(draft.radiant_picks, self.kb)
        dire = _role_map(draft.dire_picks, self.kb)
        warnings = list(draft.warnings)
        if draft.flex_picks:
            warnings.append(f"Есть flex picks: {', '.join(draft.flex_picks[:4])}; линии оценены осторожно.")
        safe = self._lane(radiant.get("carry", []), radiant.get("hard_support", []) + radiant.get("support", []), dire.get("offlane", []), dire.get("support", []) + dire.get("hard_support", []), "safe lane Radiant")
        off = self._lane(dire.get("carry", []), dire.get("hard_support", []) + dire.get("support", []), radiant.get("offlane", []), radiant.get("support", []) + radiant.get("hard_support", []), "safe lane Dire")
        mid = self._mid(radiant.get("mid", []), dire.get("mid", []))
        radiant_score = mean([safe["radiant_score"], 1 - off["dire_score"], mid["radiant_score"]])
        dire_score = 1 - radiant_score
        return LaneMatchupResult(
            safe_lane_result=safe,
            offlane_result=off,
            mid_result=mid,
            lane_score_radiant=radiant_score,
            lane_score_dire=dire_score,
            lane_delta=radiant_score - dire_score,
            lane_warnings=warnings,
        )

    def _lane(self, safe_core: list[HeroKnowledge], safe_supports: list[HeroKnowledge], off_core: list[HeroKnowledge], off_supports: list[HeroKnowledge], label: str) -> dict[str, Any]:
        safe_side = [*safe_core, *safe_supports]
        off_side = [*off_core, *off_supports]
        safe_score = _lane_side_score(safe_side, is_mid=False)
        off_score = _lane_side_score(off_side, is_mid=False)
        outcome = _outcome_label(safe_score - off_score)
        confidence = _presence_confidence(safe_side, off_side)
        return {
            "lane": label,
            "lane_pressure": _avg(safe_side, "lane_strength"),
            "kill_threat": _avg(safe_side, "burst_damage", "disable"),
            "sustain": _avg(safe_side, "sustain", "save"),
            "disable": _avg(safe_side, "disable"),
            "escape": _avg(safe_side, "mobility"),
            "range_advantage": _avg(safe_side, "lane_strength") - _avg(off_side, "lane_strength"),
            "push": _avg(safe_side, "push"),
            "harass": _avg(safe_side, "early_game", "lane_strength"),
            "support_rotation_potential": _avg(safe_supports, "mobility", "disable", "tempo"),
            "expected_lane_outcome": outcome,
            "radiant_score": clamp((safe_score - off_score + 1) / 2, 0.0, 1.0),
            "dire_score": clamp((off_score - safe_score + 1) / 2, 0.0, 1.0),
            "confidence": confidence,
        }

    def _mid(self, radiant_mid: list[HeroKnowledge], dire_mid: list[HeroKnowledge]) -> dict[str, Any]:
        radiant_score = _lane_side_score(radiant_mid, is_mid=True)
        dire_score = _lane_side_score(dire_mid, is_mid=True)
        confidence = _presence_confidence(radiant_mid, dire_mid)
        return {
            "lane": "mid",
            "lane_pressure": _avg(radiant_mid, "lane_strength"),
            "kill_threat": _avg(radiant_mid, "burst_damage", "disable"),
            "sustain": _avg(radiant_mid, "sustain"),
            "disable": _avg(radiant_mid, "disable"),
            "escape": _avg(radiant_mid, "mobility"),
            "range_advantage": _avg(radiant_mid, "lane_strength") - _avg(dire_mid, "lane_strength"),
            "push": _avg(radiant_mid, "push"),
            "harass": _avg(radiant_mid, "early_game", "lane_strength"),
            "rune_control": _avg(radiant_mid, "mobility", "tempo"),
            "support_rotation_potential": 0.5,
            "expected_lane_outcome": _outcome_label(radiant_score - dire_score),
            "radiant_score": clamp((radiant_score - dire_score + 1) / 2, 0.0, 1.0),
            "dire_score": clamp((dire_score - radiant_score + 1) / 2, 0.0, 1.0),
            "confidence": confidence,
        }


class HeroSynergyAnalyzer:
    def __init__(self, kb: HeroKnowledgeBase | None = None) -> None:
        self.kb = kb or default_hero_knowledge_base()

    def analyze(self, team_a: list[DraftHero], team_b: list[DraftHero]) -> HeroSynergyResult:
        heroes_a, warn_a = _knowledge_list(team_a, self.kb)
        heroes_b, warn_b = _knowledge_list(team_b, self.kb)
        score_a, main_a, anti_a = _synergy_score(heroes_a, "A")
        score_b, main_b, anti_b = _synergy_score(heroes_b, "B")
        return HeroSynergyResult(
            synergy_score_team_a=score_a,
            synergy_score_team_b=score_b,
            synergy_delta=score_a - score_b,
            main_synergies=[*main_a, *main_b],
            anti_synergies=[*anti_a, *anti_b],
            synergy_warnings=[*warn_a, *warn_b],
        )


class CounterpickAnalyzer:
    def __init__(self, kb: HeroKnowledgeBase | None = None) -> None:
        self.kb = kb or default_hero_knowledge_base()

    def analyze(self, team_a: list[DraftHero], team_b: list[DraftHero]) -> CounterpickResult:
        heroes_a, warn_a = _knowledge_list(team_a, self.kb)
        heroes_b, warn_b = _knowledge_list(team_b, self.kb)
        score_a, counters_a = _counter_score(heroes_a, heroes_b)
        score_b, counters_b = _counter_score(heroes_b, heroes_a)
        unanswered = _unanswered_threats(heroes_a, heroes_b) + _unanswered_threats(heroes_b, heroes_a)
        return CounterpickResult(
            counter_score_team_a=score_a,
            counter_score_team_b=score_b,
            counter_delta=score_a - score_b,
            key_counters=[*counters_a[:4], *counters_b[:4]],
            unanswered_threats=unanswered[:6],
            counter_warnings=[*warn_a, *warn_b],
        )


class WinConditionEngine:
    def __init__(self, kb: HeroKnowledgeBase | None = None) -> None:
        self.kb = kb or default_hero_knowledge_base()

    def analyze(self, team_a: list[DraftHero], team_b: list[DraftHero]) -> WinConditionResult:
        heroes_a, warn_a = _knowledge_list(team_a, self.kb)
        heroes_b, warn_b = _knowledge_list(team_b, self.kb)
        phase_a = _preferred_phase(heroes_a)
        phase_b = _preferred_phase(heroes_b)
        key_a = _key_hero(heroes_a)
        key_b = _key_hero(heroes_b)
        score_a = _win_condition_score(heroes_a)
        score_b = _win_condition_score(heroes_b)
        return WinConditionResult(
            team_a_win_condition=_win_condition_text("Team A", phase_a, key_a, heroes_a),
            team_b_win_condition=_win_condition_text("Team B", phase_b, key_b, heroes_b),
            team_a_failure_condition=_failure_text(phase_a, heroes_a),
            team_b_failure_condition=_failure_text(phase_b, heroes_b),
            timing_windows=[_timing_window("Team A", phase_a), _timing_window("Team B", phase_b)],
            win_condition_score=clamp((score_a - score_b + 1) / 2, 0.0, 1.0),
            win_condition_warnings=[*warn_a, *warn_b, *_win_warnings("Team A", heroes_a), *_win_warnings("Team B", heroes_b)],
        )


def build_draft_breakdown(
    team_a_heroes: list[str],
    team_b_heroes: list[str],
    side_a: str = "radiant",
    team_a_picks: list[PlayerHeroPick] | None = None,
    team_b_picks: list[PlayerHeroPick] | None = None,
    pre_draft_probability: float = 0.5,
    player_comfort_criterion: Any | None = None,
    roster_criterion: Any | None = None,
) -> dict[str, Any]:
    kb = default_hero_knowledge_base()
    draft = build_draft_state(team_a_heroes, team_b_heroes, side_a, team_a_picks, team_b_picks, kb)
    if side_a == "dire":
        team_a_side = draft.dire_picks
        team_b_side = draft.radiant_picks
    else:
        team_a_side = draft.radiant_picks
        team_b_side = draft.dire_picks
    team_a_knowledge, warn_a = _knowledge_list(team_a_side, kb)
    team_b_knowledge, warn_b = _knowledge_list(team_b_side, kb)
    lane = LaneMatchupAnalyzer(kb).analyze(draft)
    synergy = HeroSynergyAnalyzer(kb).analyze(team_a_side, team_b_side)
    counters = CounterpickAnalyzer(kb).analyze(team_a_side, team_b_side)
    win_conditions = WinConditionEngine(kb).analyze(team_a_side, team_b_side)
    hero_base_a = _hero_base_strength(team_a_knowledge)
    hero_base_b = _hero_base_strength(team_b_knowledge)
    comfort = _comfort_breakdown(player_comfort_criterion, roster_criterion)
    if side_a == "dire":
        lane_delta = -lane.lane_delta
    else:
        lane_delta = lane.lane_delta
    components = {
        "hero_base_strength": hero_base_a - hero_base_b,
        "lanes": lane_delta,
        "synergy": synergy.synergy_delta,
        "counterpicks": counters.counter_delta,
        "win_conditions": (win_conditions.win_condition_score - 0.5) * 2,
        "player_comfort": comfort["player_delta"],
        "team_comfort": comfort["team_delta"],
    }
    raw_delta = (
        components["hero_base_strength"] * 0.12
        + components["lanes"] * 0.12
        + components["synergy"] * 0.18
        + components["counterpicks"] * 0.14
        + components["win_conditions"] * 0.16
        + components["player_comfort"] * 0.12
        + components["team_comfort"] * 0.06
    )
    draft_confidence = _draft_confidence(draft, [*warn_a, *warn_b, *lane.lane_warnings, *synergy.synergy_warnings, *counters.counter_warnings])
    capped_delta = clamp(raw_delta * draft_confidence, -0.12, 0.12)
    post_draft_probability = clamp(pre_draft_probability + capped_delta, 0.05, 0.95)
    main_reasons = _main_delta_reasons(components)
    warnings = [
        *draft.warnings,
        *warn_a,
        *warn_b,
        *lane.lane_warnings,
        *synergy.synergy_warnings,
        *counters.counter_warnings,
        *win_conditions.win_condition_warnings,
    ]
    if abs(raw_delta) > 0.12:
        warnings.append("Draft impact ограничен, чтобы драфт без высокой проверки не менял прогноз экстремально.")
    if not draft.is_complete:
        warnings.append("Драфт неполный: итоговая post-draft оценка предварительная.")
    return {
        "draft_score": clamp((capped_delta / 0.24) + 0.5, 0.0, 1.0),
        "hero_base_strength": {
            "team_a": hero_base_a,
            "team_b": hero_base_b,
            "delta": hero_base_a - hero_base_b,
        },
        "lane_breakdown": lane.to_dict(),
        "synergy_breakdown": synergy.to_dict(),
        "counter_breakdown": counters.to_dict(),
        "comfort_breakdown": comfort,
        "win_conditions": win_conditions.to_dict(),
        "draft_warnings": _dedupe(warnings),
        "draft_confidence": draft_confidence,
        "pre_draft_probability": pre_draft_probability,
        "post_draft_probability": post_draft_probability,
        "draft_probability_delta": post_draft_probability - pre_draft_probability,
        "main_reasons_for_delta": main_reasons,
        "draft_state": draft.to_dict(),
        "component_deltas": components,
    }


def _hero_base_strength(heroes: list[HeroKnowledge]) -> float:
    if not heroes:
        return 0.5
    return clamp(mean([_avg([hero], "early_game", "mid_game", "late_game", "scaling", "teamfight", "tempo") for hero in heroes]), 0.0, 1.0)


def _comfort_breakdown(player_comfort_criterion: Any | None, roster_criterion: Any | None) -> dict[str, Any]:
    player_a = float(getattr(player_comfort_criterion, "team_a_percent", 50.0) or 50.0) / 100
    player_b = float(getattr(player_comfort_criterion, "team_b_percent", 50.0) or 50.0) / 100
    team_a = float(getattr(roster_criterion, "team_a_percent", 50.0) or 50.0) / 100
    team_b = float(getattr(roster_criterion, "team_b_percent", 50.0) or 50.0) / 100
    return {
        "player_hero_comfort": {
            "team_a": player_a,
            "team_b": player_b,
            "delta": player_a - player_b,
            "available": bool(getattr(player_comfort_criterion, "available", False)),
        },
        "team_hero_comfort": {
            "team_a": team_a,
            "team_b": team_b,
            "delta": team_a - team_b,
            "available": bool(getattr(roster_criterion, "available", False)),
            "note": "TeamHeroComfort пока использует стабильность состава как осторожный proxy до отдельной истории hero-team.",
        },
        "player_delta": player_a - player_b if getattr(player_comfort_criterion, "available", False) else 0.0,
        "team_delta": team_a - team_b if getattr(roster_criterion, "available", False) else 0.0,
    }


def _draft_confidence(draft: DraftState, warnings: list[str]) -> float:
    score = 0.72
    if draft.is_complete:
        score += 0.18
    else:
        missing_slots = (5 - min(5, len(draft.radiant_picks))) + (5 - min(5, len(draft.dire_picks)))
        score -= min(0.30, missing_slots * 0.04)
    if draft.flex_picks:
        score -= min(0.14, len(draft.flex_picks) * 0.025)
    if draft.side_assignment != "known":
        score -= 0.12
    if warnings:
        score -= min(0.18, len(warnings) * 0.025)
    return clamp(score, 0.20, 0.95)


def _main_delta_reasons(components: dict[str, float]) -> list[str]:
    labels = {
        "hero_base_strength": "базовая сила героев",
        "lanes": "линии",
        "synergy": "синергия",
        "counterpicks": "контрпики",
        "win_conditions": "условия победы",
        "player_comfort": "комфорт игроков",
        "team_comfort": "комфорт команды",
    }
    ordered = sorted(components.items(), key=lambda item: abs(item[1]), reverse=True)
    reasons: list[str] = []
    for key, value in ordered[:4]:
        if abs(value) < 0.035:
            continue
        side = "Team A" if value > 0 else "Team B"
        reasons.append(f"{labels[key]}: преимущество {side}")
    return reasons or ["Драфтовые факторы близки к нейтральным."]


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def build_draft_state(
    team_a_heroes: list[str],
    team_b_heroes: list[str],
    side_a: str = "radiant",
    team_a_picks: list[PlayerHeroPick] | None = None,
    team_b_picks: list[PlayerHeroPick] | None = None,
    kb: HeroKnowledgeBase | None = None,
) -> DraftState:
    if team_a_picks:
        team_a = [DraftHero(pick.hero_name, pick.hero_id, _role_from_lane(pick.lane_role), pick) for pick in team_a_picks]
    else:
        team_a = [DraftHero(name) for name in team_a_heroes]
    if team_b_picks:
        team_b = [DraftHero(pick.hero_name, pick.hero_id, _role_from_lane(pick.lane_role), pick) for pick in team_b_picks]
    else:
        team_b = [DraftHero(name) for name in team_b_heroes]
    if side_a == "dire":
        radiant, dire = team_b, team_a
    else:
        radiant, dire = team_a, team_b
    state = DraftState.from_names(
        [hero.name for hero in radiant],
        [hero.name for hero in dire],
        side_assignment="known" if side_a in {"radiant", "dire"} else "unknown",
        kb=kb,
    )
    return DraftState(
        radiant_picks=radiant,
        dire_picks=dire,
        radiant_bans=state.radiant_bans,
        dire_bans=state.dire_bans,
        pick_order=state.pick_order,
        ban_order=state.ban_order,
        draft_stage=state.draft_stage,
        known_roles={hero.name: hero.role for hero in [*radiant, *dire] if hero.role},
        possible_roles=state.possible_roles,
        flex_picks=state.flex_picks,
        missing_roles={"radiant": _missing_roles(radiant, kb or default_hero_knowledge_base()), "dire": _missing_roles(dire, kb or default_hero_knowledge_base())},
        side_assignment=state.side_assignment,
        warnings=state.warnings,
    )


def _knowledge_list(heroes: list[DraftHero], kb: HeroKnowledgeBase) -> tuple[list[HeroKnowledge], list[str]]:
    result: list[HeroKnowledge] = []
    warnings: list[str] = []
    for hero in heroes:
        knowledge, hero_warnings = kb.get(hero.name, hero.hero_id)
        result.append(knowledge)
        warnings.extend(hero_warnings)
    return result, warnings


def _role_map(heroes: list[DraftHero], kb: HeroKnowledgeBase) -> dict[str, list[HeroKnowledge]]:
    mapped = {role: [] for role in ROLES}
    for hero in heroes:
        knowledge, _warnings = kb.get(hero.name, hero.hero_id)
        role = hero.role or (knowledge.preferred_roles[0] if knowledge.preferred_roles else knowledge.possible_roles[0] if knowledge.possible_roles else "support")
        mapped.setdefault(role, []).append(knowledge)
    return mapped


def _missing_roles(heroes: list[DraftHero], kb: HeroKnowledgeBase) -> list[str]:
    present: set[str] = set()
    for hero in heroes:
        knowledge, _warnings = kb.get(hero.name, hero.hero_id)
        role = hero.role or (knowledge.preferred_roles[0] if knowledge.preferred_roles else None)
        if role:
            present.add(role)
    return [role for role in ROLES if role not in present]


def _role_from_lane(lane_role: int) -> str | None:
    return {1: "carry", 2: "mid", 3: "offlane", 4: "support", 5: "hard_support"}.get(lane_role)


def _avg(heroes: list[HeroKnowledge], *fields: str) -> float:
    if not heroes or not fields:
        return 0.5
    values = [hero.value(field) for hero in heroes for field in fields]
    return sum(values) / len(values) if values else 0.5


def _lane_side_score(heroes: list[HeroKnowledge], *, is_mid: bool) -> float:
    if not heroes:
        return 0.5
    base = _avg(heroes, "lane_strength", "early_game", "disable", "sustain")
    if is_mid:
        base = (base * 0.75) + (_avg(heroes, "mobility", "tempo", "wave_clear") * 0.25)
    else:
        base = (base * 0.82) + (_avg(heroes, "burst_damage", "save") * 0.18)
    return clamp(base, 0.0, 1.0)


def _presence_confidence(left: list[HeroKnowledge], right: list[HeroKnowledge]) -> float:
    total = len(left) + len(right)
    if total <= 1:
        return 0.35
    if total <= 3:
        return 0.62
    return 0.82


def _outcome_label(delta: float) -> str:
    if delta > 0.12:
        return "преимущество Radiant"
    if delta < -0.12:
        return "преимущество Dire"
    return "примерно равная линия"


def _synergy_score(heroes: list[HeroKnowledge], label: str) -> tuple[float, list[str], list[str]]:
    if not heroes:
        return 0.5, [], [f"{label}: нет данных по героям"]
    teamfight_setup = (_avg(heroes, "teamfight") + _avg(heroes, "disable", "initiation")) / 2
    pickoff = (_avg(heroes, "pickoff") + _avg(heroes, "disable", "mobility")) / 2
    objectives = (_avg(heroes, "push", "tower_damage") + _avg(heroes, "roshan")) / 2
    save = _avg(heroes, "save", "sustain", "counter_initiation")
    control_balance = _avg(heroes, "disable", "bkb_piercing_control")
    tempo = 1 - abs(_avg(heroes, "tempo") - _avg(heroes, "early_game"))
    scaling = 1 - abs(_avg(heroes, "scaling") - _avg(heroes, "late_game"))
    score = clamp(mean([teamfight_setup, pickoff, objectives, save, control_balance, tempo, scaling]), 0.0, 1.0)
    main: list[str] = []
    anti: list[str] = []
    if teamfight_setup > 0.62:
        main.append(f"{label}: сильная связка teamfight + setup")
    if objectives > 0.62:
        main.append(f"{label}: хороший путь через Roshan/вышки")
    if save > 0.62:
        main.append(f"{label}: есть сейвы и перезапуск драки")
    if _avg(heroes, "tempo", "early_game") > 0.65 and _avg(heroes, "tower_damage") < 0.38:
        anti.append(f"{label}: много раннего темпа, но мало урона по вышкам")
    if _avg(heroes, "greediness") > 0.68 and _avg(heroes, "early_game") < 0.48:
        anti.append(f"{label}: greedy cores без явного пространства")
    if _avg(heroes, "disable") < 0.35:
        anti.append(f"{label}: мало catch/контроля")
    if _avg(heroes, "wave_clear") < 0.35:
        anti.append(f"{label}: мало wave clear")
    return score, main, anti


def _counter_score(attackers: list[HeroKnowledge], defenders: list[HeroKnowledge]) -> tuple[float, list[str]]:
    hits: list[str] = []
    score = 0.5
    defender_names = {hero.name for hero in defenders}
    for attacker in attackers:
        for counter in attacker.common_counters:
            if counter in defender_names:
                score += 0.08
                hits.append(f"{attacker.name} отвечает на {counter}")
        for defender in defenders:
            if attacker.name in defender.vulnerable_against:
                score += 0.07
                hits.append(f"{attacker.name} закрывает слабость {defender.name}")
    bkb_answers = _avg(attackers, "bkb_piercing_control", "disable")
    save_answers = _avg(attackers, "dispel", "burst_damage")
    score += (bkb_answers - 0.5) * 0.12 + (save_answers - 0.5) * 0.08
    return clamp(score, 0.0, 1.0), hits


def _unanswered_threats(team: list[HeroKnowledge], opponents: list[HeroKnowledge]) -> list[str]:
    threats: list[str] = []
    if _avg(team, "mobility", "pickoff") > 0.68 and _avg(opponents, "disable") < 0.45:
        threats.append("мобильные герои без достаточного контроля")
    if _avg(team, "scaling") > 0.72 and _avg(opponents, "tempo", "push") < 0.48:
        threats.append("late-game scaling без быстрого наказания")
    if _avg(team, "save") > 0.70 and _avg(opponents, "burst_damage", "dispel") < 0.45:
        threats.append("сейвы без явного ответа")
    return threats


def _preferred_phase(heroes: list[HeroKnowledge]) -> str:
    early = _avg(heroes, "early_game", "tempo")
    mid = _avg(heroes, "mid_game", "teamfight", "pickoff")
    late = _avg(heroes, "late_game", "scaling")
    values = {"early": early, "mid": mid, "late": late}
    return max(values.items(), key=lambda item: item[1])[0]


def _key_hero(heroes: list[HeroKnowledge]) -> str:
    if not heroes:
        return "не определён"
    return max(heroes, key=lambda hero: hero.scaling + hero.tempo + hero.teamfight + hero.roshan).name


def _win_condition_score(heroes: list[HeroKnowledge]) -> float:
    if not heroes:
        return 0.5
    phase_coherence = max(_avg(heroes, "early_game", "tempo"), _avg(heroes, "mid_game", "teamfight"), _avg(heroes, "late_game", "scaling"))
    objective_tools = _avg(heroes, "push", "tower_damage", "roshan", "wave_clear")
    comeback = _avg(heroes, "wave_clear", "teamfight", "save", "high_ground") if hasattr(heroes[0], "high_ground") else _avg(heroes, "wave_clear", "teamfight", "save")
    return clamp(phase_coherence * 0.45 + objective_tools * 0.35 + comeback * 0.20, 0.0, 1.0)


def _win_condition_text(team: str, phase: str, key_hero: str, heroes: list[HeroKnowledge]) -> str:
    if phase == "early":
        return f"{team}: выиграть линии, ускорить темп и конвертировать преимущество в вышки; ключевой герой: {key_hero}."
    if phase == "late":
        return f"{team}: пережить ранний темп и вывести scaling-героев в позднюю игру; ключевой герой: {key_hero}."
    if _avg(heroes, "roshan") > 0.62:
        return f"{team}: забрать Roshan в mid game и через Aegis открыть карту; ключевой герой: {key_hero}."
    return f"{team}: найти mid-game драки и закрепить карту через pickoff/teamfight; ключевой герой: {key_hero}."


def _failure_text(phase: str, heroes: list[HeroKnowledge]) -> str:
    if phase == "early":
        return "Если ранний темп не даёт преимущества до 18-22 минуты, драфт теряет ценность."
    if phase == "late":
        return "Если команда проигрывает карту до ключевых предметов, scaling может не успеть раскрыться."
    if _avg(heroes, "tower_damage") < 0.35:
        return "Можно выиграть драку, но не забрать объекты и не закрыть карту."
    return "Главный риск — проиграть ключевой mid-game fight и потерять Roshan/карту."


def _timing_window(team: str, phase: str) -> str:
    return {
        "early": f"{team}: 8-18 минута",
        "mid": f"{team}: 16-30 минута",
        "late": f"{team}: после 32 минуты",
    }.get(phase, f"{team}: timing неизвестен")


def _win_warnings(team: str, heroes: list[HeroKnowledge]) -> list[str]:
    warnings: list[str] = []
    if _avg(heroes, "roshan") > 0.65 and _avg(heroes, "teamfight") < 0.45:
        warnings.append(f"{team}: Roshan-зависимость без надёжной драки.")
    if _avg(heroes, "late_game", "scaling") > 0.72 and _avg(heroes, "early_game") < 0.42:
        warnings.append(f"{team}: высокий scaling risk, нужно пережить линии.")
    if _avg(heroes, "push", "tower_damage") < 0.35:
        warnings.append(f"{team}: мало инструментов для быстрого закрытия карты.")
    return warnings

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .draft import HERO_NAMES_BY_ID, normalize_hero_name

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_KB_PATH = ROOT_DIR / "data" / "hero_knowledge_base.json"
NUMERIC_FIELDS = (
    "lane_strength",
    "early_game",
    "mid_game",
    "late_game",
    "scaling",
    "teamfight",
    "pickoff",
    "push",
    "roshan",
    "wave_clear",
    "tower_damage",
    "burst_damage",
    "sustain",
    "save",
    "disable",
    "initiation",
    "counter_initiation",
    "bkb_piercing_control",
    "dispel",
    "mobility",
    "greediness",
    "tempo",
)


@dataclass(frozen=True)
class HeroKnowledge:
    name: str
    hero_id: int | None
    possible_roles: tuple[str, ...]
    preferred_roles: tuple[str, ...]
    lane_strength: float
    early_game: float
    mid_game: float
    late_game: float
    scaling: float
    teamfight: float
    pickoff: float
    push: float
    roshan: float
    wave_clear: float
    tower_damage: float
    burst_damage: float
    sustain: float
    save: float
    disable: float
    initiation: float
    counter_initiation: float
    bkb_piercing_control: float
    dispel: float
    mobility: float
    greediness: float
    tempo: float
    damage_type: str
    common_lane_partners: tuple[str, ...]
    common_counters: tuple[str, ...]
    vulnerable_against: tuple[str, ...]
    known: bool = True

    def value(self, key: str) -> float:
        return float(getattr(self, key, 0.5))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "hero_id": self.hero_id,
            "possible_roles": list(self.possible_roles),
            "preferred_roles": list(self.preferred_roles),
            **{field: self.value(field) for field in NUMERIC_FIELDS},
            "damage_type": self.damage_type,
            "common_lane_partners": list(self.common_lane_partners),
            "common_counters": list(self.common_counters),
            "vulnerable_against": list(self.vulnerable_against),
            "known": self.known,
        }


def neutral_hero(name: str, hero_id: int | None = None) -> HeroKnowledge:
    return HeroKnowledge(
        name=name or (HERO_NAMES_BY_ID.get(hero_id or 0, f"Hero {hero_id}") if hero_id else "Unknown hero"),
        hero_id=hero_id,
        possible_roles=("carry", "mid", "offlane", "support", "hard_support"),
        preferred_roles=(),
        lane_strength=0.5,
        early_game=0.5,
        mid_game=0.5,
        late_game=0.5,
        scaling=0.5,
        teamfight=0.5,
        pickoff=0.5,
        push=0.5,
        roshan=0.5,
        wave_clear=0.5,
        tower_damage=0.5,
        burst_damage=0.5,
        sustain=0.5,
        save=0.5,
        disable=0.5,
        initiation=0.5,
        counter_initiation=0.5,
        bkb_piercing_control=0.5,
        dispel=0.5,
        mobility=0.5,
        greediness=0.5,
        tempo=0.5,
        damage_type="mixed",
        common_lane_partners=(),
        common_counters=(),
        vulnerable_against=(),
        known=False,
    )


@dataclass(frozen=True)
class HeroKnowledgeBase:
    by_name: dict[str, HeroKnowledge]
    by_id: dict[int, HeroKnowledge]

    @classmethod
    def load(cls, path: str | Path = DEFAULT_KB_PATH) -> "HeroKnowledgeBase":
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {"heroes": {}}
        by_name: dict[str, HeroKnowledge] = {}
        by_id: dict[int, HeroKnowledge] = {}
        for name, row in payload.get("heroes", {}).items():
            if not isinstance(row, dict):
                continue
            hero = _hero_from_row(name, row)
            by_name[normalize_hero_name(hero.name)] = hero
            if hero.hero_id:
                by_id[hero.hero_id] = hero
        return cls(by_name=by_name, by_id=by_id)

    def get(self, name: str | None = None, hero_id: int | None = None) -> tuple[HeroKnowledge, list[str]]:
        if hero_id and hero_id in self.by_id:
            return self.by_id[hero_id], []
        if name:
            hero = self.by_name.get(normalize_hero_name(name))
            if hero:
                return hero, []
        fallback_name = name or (HERO_NAMES_BY_ID.get(hero_id or 0, f"Hero {hero_id}") if hero_id else "Unknown hero")
        return neutral_hero(fallback_name, hero_id), [f"Герой {fallback_name} отсутствует в hero knowledge base, использованы нейтральные значения."]


@lru_cache(maxsize=1)
def default_hero_knowledge_base() -> HeroKnowledgeBase:
    return HeroKnowledgeBase.load()


def _hero_from_row(name: str, row: dict[str, Any]) -> HeroKnowledge:
    values = {field: _safe_float(row.get(field), 0.5) for field in NUMERIC_FIELDS}
    return HeroKnowledge(
        name=name,
        hero_id=_safe_int(row.get("hero_id")),
        possible_roles=tuple(str(value) for value in row.get("possible_roles", []) if value),
        preferred_roles=tuple(str(value) for value in row.get("preferred_roles", []) if value),
        damage_type=str(row.get("damage_type") or "mixed"),
        common_lane_partners=tuple(str(value) for value in row.get("common_lane_partners", []) if value),
        common_counters=tuple(str(value) for value in row.get("common_counters", []) if value),
        vulnerable_against=tuple(str(value) for value in row.get("vulnerable_against", []) if value),
        known=True,
        **values,
    )


def _safe_float(value: Any, default: float) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None

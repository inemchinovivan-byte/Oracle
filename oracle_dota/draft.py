from __future__ import annotations

from dataclasses import dataclass

from .features import clamp
from .hero_stats import HeroStatsDataset, hero_stats_criteria
from .models import Criterion


@dataclass(frozen=True)
class HeroProfile:
    name: str
    hero_id: int
    aliases: tuple[str, ...]
    tags: dict[str, float]
    counters: tuple[str, ...] = ()


def normalize_hero_name(value: str) -> str:
    return "".join(character for character in value.lower() if character.isalnum())


HEROES = [
    HeroProfile("Anti-Mage", 1, ("am", "antimage"), {"scaling": 0.95, "split_push": 0.70, "pickoff": 0.25}, ("Medusa", "Storm Spirit")),
    HeroProfile("Axe", 2, (), {"initiation": 0.80, "teamfight": 0.65, "lane_pressure": 0.60, "control": 0.55}, ("Phantom Lancer", "Dazzle")),
    HeroProfile("Bane", 3, (), {"control": 0.80, "pickoff": 0.55, "save": 0.35, "lane_pressure": 0.45}, ("Puck", "Storm Spirit")),
    HeroProfile("Batrider", 65, (), {"initiation": 0.95, "pickoff": 0.80, "control": 0.75, "lane_pressure": 0.45}, ("Templar Assassin", "Sniper")),
    HeroProfile("Beastmaster", 38, (), {"push": 0.80, "vision": 0.75, "lane_pressure": 0.65, "roshan": 0.55}, ("Chen", "Enchantress")),
    HeroProfile("Bloodseeker", 4, (), {"tempo": 0.60, "pickoff": 0.65, "lane_pressure": 0.60, "scaling": 0.45}, ("Pangolier", "Slark")),
    HeroProfile("Bristleback", 99, ("bb",), {"durability": 0.90, "sustain": 0.60, "lane_pressure": 0.70, "scaling": 0.55}, ()),
    HeroProfile("Chen", 66, (), {"push": 0.85, "sustain": 0.65, "roshan": 0.60, "tempo": 0.75}, ()),
    HeroProfile("Clockwerk", 51, (), {"initiation": 0.70, "pickoff": 0.70, "vision": 0.45, "control": 0.50}, ("Sniper", "Tinker")),
    HeroProfile("Crystal Maiden", 5, ("cm",), {"control": 0.60, "teamfight": 0.50, "sustain": 0.35, "lane_pressure": 0.35}, ()),
    HeroProfile("Dark Seer", 55, (), {"teamfight": 0.90, "counter_initiation": 0.80, "scaling": 0.45}, ("Phantom Lancer", "Naga Siren")),
    HeroProfile("Dazzle", 50, (), {"save": 0.90, "sustain": 0.65, "lane_pressure": 0.45}, ("Axe", "Necrophos")),
    HeroProfile("Death Prophet", 43, ("dp",), {"push": 0.85, "teamfight": 0.65, "sustain": 0.55, "tempo": 0.70}, ()),
    HeroProfile("Disruptor", 87, (), {"control": 0.85, "teamfight": 0.70, "pickoff": 0.55, "catch": 0.85}, ("Anti-Mage", "Storm Spirit")),
    HeroProfile("Doom", 69, (), {"control": 0.90, "scaling": 0.65, "pickoff": 0.65, "teamfight": 0.45}, ("Storm Spirit", "Morphling")),
    HeroProfile("Drow Ranger", 6, ("drow",), {"scaling": 0.78, "push": 0.60, "lane_pressure": 0.55, "high_ground": 0.55}, ()),
    HeroProfile("Dragon Knight", 49, ("dk",), {"durability": 0.80, "push": 0.70, "control": 0.45, "tempo": 0.55}, ()),
    HeroProfile("Dawnbreaker", 135, (), {"sustain": 0.60, "save": 0.45, "teamfight": 0.60, "durability": 0.65}, ()),
    HeroProfile("Dark Willow", 119, (), {"control": 0.70, "teamfight": 0.65, "save": 0.35, "pickoff": 0.55}, ()),
    HeroProfile("Earth Spirit", 107, (), {"initiation": 0.75, "control": 0.70, "pickoff": 0.65, "tempo": 0.55}, ()),
    HeroProfile("Earthshaker", 7, ("es",), {"teamfight": 0.95, "control": 0.80, "counter_initiation": 0.75}, ("Phantom Lancer", "Naga Siren")),
    HeroProfile("Ember Spirit", 106, (), {"pickoff": 0.70, "scaling": 0.65, "wave_clear": 0.75, "tempo": 0.55}, ()),
    HeroProfile("Enchantress", 58, (), {"lane_pressure": 0.75, "push": 0.55, "sustain": 0.45, "tempo": 0.60}, ()),
    HeroProfile("Faceless Void", 41, ("void",), {"teamfight": 0.90, "scaling": 0.85, "initiation": 0.55, "control": 0.60}, ("Sniper", "Drow Ranger")),
    HeroProfile("Invoker", 74, (), {"control": 0.65, "teamfight": 0.65, "scaling": 0.70, "wave_clear": 0.65}, ()),
    HeroProfile("Io", 91, (), {"save": 0.85, "sustain": 0.80, "tempo": 0.55}, ("Legion Commander", "Doom")),
    HeroProfile("Jakiro", 64, (), {"teamfight": 0.65, "push": 0.70, "wave_clear": 0.75, "control": 0.45, "high_ground": 0.50}, ()),
    HeroProfile("Juggernaut", 8, ("jugg",), {"lane_pressure": 0.60, "push": 0.45, "scaling": 0.65, "sustain": 0.45}, ()),
    HeroProfile("Kunkka", 23, (), {"teamfight": 0.70, "control": 0.65, "durability": 0.55, "save": 0.30}, ()),
    HeroProfile("Keeper of the Light", 90, ("kotl",), {"wave_clear": 0.85, "sustain": 0.45, "teamfight": 0.45, "tempo": 0.55}, ()),
    HeroProfile("Leshrac", 52, (), {"push": 0.90, "teamfight": 0.70, "tempo": 0.75, "wave_clear": 0.75}, ()),
    HeroProfile("Lina", 25, (), {"lane_pressure": 0.70, "pickoff": 0.65, "control": 0.45, "tempo": 0.55}, ()),
    HeroProfile("Lion", 26, (), {"control": 0.85, "pickoff": 0.80, "lane_pressure": 0.45}, ()),
    HeroProfile("Lich", 31, (), {"save": 0.55, "sustain": 0.40, "teamfight": 0.70, "lane_pressure": 0.50}, ()),
    HeroProfile("Luna", 48, (), {"push": 0.75, "roshan": 0.65, "scaling": 0.75, "teamfight": 0.55}, ()),
    HeroProfile("Marci", 136, (), {"save": 0.45, "initiation": 0.60, "pickoff": 0.60, "lane_pressure": 0.55}, ()),
    HeroProfile("Magnus", 97, (), {"teamfight": 0.95, "initiation": 0.85, "scaling": 0.55, "empower": 0.85}, ("Phantom Assassin", "Juggernaut")),
    HeroProfile("Mars", 129, (), {"teamfight": 0.80, "initiation": 0.70, "control": 0.65, "lane_pressure": 0.55}, ()),
    HeroProfile("Medusa", 94, ("dusa",), {"scaling": 0.98, "teamfight": 0.65, "durability": 0.85}, ()),
    HeroProfile("Mirana", 9, (), {"pickoff": 0.60, "control": 0.45, "tempo": 0.45}, ()),
    HeroProfile("Morphling", 10, ("morph",), {"scaling": 0.90, "durability": 0.55, "lane_pressure": 0.55}, ()),
    HeroProfile("Naga Siren", 89, ("naga",), {"split_push": 0.95, "scaling": 0.90, "control": 0.55, "teamfight": 0.45}, ()),
    HeroProfile("Nature's Prophet", 53, ("furion", "np", "natures prophet"), {"push": 0.85, "split_push": 0.90, "tempo": 0.65, "vision": 0.35}, ()),
    HeroProfile("Necrophos", 36, ("necro",), {"sustain": 0.85, "teamfight": 0.55, "durability": 0.65}, ("Dazzle", "Huskar")),
    HeroProfile("Omniknight", 57, ("omni",), {"save": 0.95, "sustain": 0.70, "durability": 0.55}, ("Legion Commander", "Axe")),
    HeroProfile("Oracle", 111, (), {"save": 0.95, "sustain": 0.60, "lane_pressure": 0.40}, ("Faceless Void", "Legion Commander")),
    HeroProfile("Pangolier", 120, ("pango",), {"teamfight": 0.85, "control": 0.75, "wave_clear": 0.55, "tempo": 0.55}, ()),
    HeroProfile("Phantom Assassin", 44, ("pa",), {"scaling": 0.82, "pickoff": 0.55, "roshan": 0.45}, ()),
    HeroProfile("Phantom Lancer", 12, ("pl",), {"scaling": 0.90, "split_push": 0.65, "durability": 0.45}, ()),
    HeroProfile("Phoenix", 110, (), {"teamfight": 0.85, "sustain": 0.65, "counter_initiation": 0.55}, ()),
    HeroProfile("Puck", 13, (), {"initiation": 0.75, "control": 0.75, "wave_clear": 0.65, "tempo": 0.65}, ()),
    HeroProfile("Queen of Pain", 39, ("qop",), {"tempo": 0.65, "pickoff": 0.65, "lane_pressure": 0.60}, ()),
    HeroProfile("Rubick", 86, (), {"control": 0.55, "counter_initiation": 0.55, "teamfight": 0.45}, ()),
    HeroProfile("Shadow Demon", 79, ("sd",), {"save": 0.75, "control": 0.55, "counter_initiation": 0.50}, ("Luna", "Morphling")),
    HeroProfile("Shadow Fiend", 11, ("sf",), {"lane_pressure": 0.80, "push": 0.55, "scaling": 0.70, "roshan": 0.50}, ()),
    HeroProfile("Shadow Shaman", 27, ("shaman", "ss"), {"push": 0.75, "control": 0.85, "pickoff": 0.55}, ()),
    HeroProfile("Slardar", 28, (), {"roshan": 0.90, "initiation": 0.60, "control": 0.55, "lane_pressure": 0.55}, ()),
    HeroProfile("Snapfire", 128, (), {"teamfight": 0.70, "wave_clear": 0.60, "save": 0.35, "lane_pressure": 0.55}, ()),
    HeroProfile("Sniper", 35, (), {"scaling": 0.70, "high_ground": 0.90, "push": 0.45}, ()),
    HeroProfile("Spirit Breaker", 71, ("bara", "sb"), {"initiation": 0.70, "pickoff": 0.75, "vision": 0.45, "tempo": 0.60}, ()),
    HeroProfile("Storm Spirit", 17, ("storm",), {"pickoff": 0.90, "scaling": 0.65, "tempo": 0.55}, ("Sniper", "Drow Ranger")),
    HeroProfile("Sven", 18, (), {"scaling": 0.80, "push": 0.55, "teamfight": 0.55, "empower": 0.30}, ()),
    HeroProfile("Templar Assassin", 46, ("ta",), {"roshan": 0.95, "lane_pressure": 0.75, "tempo": 0.70, "push": 0.45}, ()),
    HeroProfile("Terrorblade", 109, ("tb",), {"scaling": 0.95, "push": 0.75, "durability": 0.55, "roshan": 0.55}, ()),
    HeroProfile("Treant Protector", 83, ("treant",), {"save": 0.75, "sustain": 0.70, "teamfight": 0.55, "high_ground": 0.65}, ()),
    HeroProfile("Tiny", 19, (), {"initiation": 0.65, "pickoff": 0.70, "push": 0.50, "tempo": 0.60}, ()),
    HeroProfile("Tusk", 100, (), {"save": 0.55, "initiation": 0.60, "pickoff": 0.65, "tempo": 0.55}, ()),
    HeroProfile("Underlord", 108, (), {"teamfight": 0.65, "wave_clear": 0.70, "durability": 0.70, "high_ground": 0.55}, ()),
    HeroProfile("Undying", 85, (), {"sustain": 0.75, "teamfight": 0.60, "lane_pressure": 0.70, "durability": 0.60}, ()),
    HeroProfile("Ursa", 70, (), {"roshan": 0.95, "lane_pressure": 0.70, "pickoff": 0.55, "tempo": 0.60}, ()),
    HeroProfile("Vengeful Spirit", 20, ("venge",), {"save": 0.60, "push": 0.45, "teamfight": 0.40}, ()),
    HeroProfile("Void Spirit", 126, (), {"pickoff": 0.75, "tempo": 0.65, "control": 0.45}, ()),
    HeroProfile("Warlock", 37, (), {"teamfight": 0.80, "sustain": 0.65, "counter_initiation": 0.55}, ()),
    HeroProfile("Windranger", 21, ("wr",), {"pickoff": 0.55, "lane_pressure": 0.55, "push": 0.35}, ()),
    HeroProfile("Winter Wyvern", 112, ("wyvern", "ww"), {"save": 0.80, "counter_initiation": 0.85, "teamfight": 0.65}, ()),
    HeroProfile("Witch Doctor", 30, ("wd",), {"teamfight": 0.60, "sustain": 0.45, "lane_pressure": 0.45}, ()),
]

HERO_NAMES_BY_ID = {
    1: "Anti-Mage",
    2: "Axe",
    3: "Bane",
    4: "Bloodseeker",
    5: "Crystal Maiden",
    6: "Drow Ranger",
    7: "Earthshaker",
    8: "Juggernaut",
    9: "Mirana",
    10: "Morphling",
    11: "Shadow Fiend",
    12: "Phantom Lancer",
    13: "Puck",
    14: "Pudge",
    15: "Razor",
    16: "Sand King",
    17: "Storm Spirit",
    18: "Sven",
    19: "Tiny",
    20: "Vengeful Spirit",
    21: "Windranger",
    22: "Zeus",
    23: "Kunkka",
    25: "Lina",
    26: "Lion",
    27: "Shadow Shaman",
    28: "Slardar",
    29: "Tidehunter",
    30: "Witch Doctor",
    31: "Lich",
    32: "Riki",
    33: "Enigma",
    34: "Tinker",
    35: "Sniper",
    36: "Necrophos",
    37: "Warlock",
    38: "Beastmaster",
    39: "Queen of Pain",
    40: "Venomancer",
    41: "Faceless Void",
    42: "Wraith King",
    43: "Death Prophet",
    44: "Phantom Assassin",
    45: "Pugna",
    46: "Templar Assassin",
    47: "Viper",
    48: "Luna",
    49: "Dragon Knight",
    50: "Dazzle",
    51: "Clockwerk",
    52: "Leshrac",
    53: "Nature's Prophet",
    54: "Lifestealer",
    55: "Dark Seer",
    56: "Clinkz",
    57: "Omniknight",
    58: "Enchantress",
    59: "Huskar",
    60: "Night Stalker",
    61: "Broodmother",
    62: "Bounty Hunter",
    63: "Weaver",
    64: "Jakiro",
    65: "Batrider",
    66: "Chen",
    67: "Spectre",
    68: "Ancient Apparition",
    69: "Doom",
    70: "Ursa",
    71: "Spirit Breaker",
    72: "Gyrocopter",
    73: "Alchemist",
    74: "Invoker",
    75: "Silencer",
    76: "Outworld Destroyer",
    77: "Lycan",
    78: "Brewmaster",
    79: "Shadow Demon",
    80: "Lone Druid",
    81: "Chaos Knight",
    82: "Meepo",
    83: "Treant Protector",
    84: "Ogre Magi",
    85: "Undying",
    86: "Rubick",
    87: "Disruptor",
    88: "Nyx Assassin",
    89: "Naga Siren",
    90: "Keeper of the Light",
    91: "Io",
    92: "Visage",
    93: "Slark",
    94: "Medusa",
    95: "Troll Warlord",
    96: "Centaur Warrunner",
    97: "Magnus",
    98: "Timbersaw",
    99: "Bristleback",
    100: "Tusk",
    101: "Skywrath Mage",
    102: "Abaddon",
    103: "Elder Titan",
    104: "Legion Commander",
    105: "Techies",
    106: "Ember Spirit",
    107: "Earth Spirit",
    108: "Underlord",
    109: "Terrorblade",
    110: "Phoenix",
    111: "Oracle",
    112: "Winter Wyvern",
    113: "Arc Warden",
    114: "Monkey King",
    119: "Dark Willow",
    120: "Pangolier",
    121: "Grimstroke",
    123: "Hoodwink",
    126: "Void Spirit",
    128: "Snapfire",
    129: "Mars",
    131: "Ringmaster",
    135: "Dawnbreaker",
    136: "Marci",
    137: "Primal Beast",
    138: "Muerta",
    145: "Kez",
    155: "Largo",
}

TAGGED_HERO_IDS = {hero.hero_id for hero in HEROES}
HERO_REGISTRY = [
    *HEROES,
    *(
        HeroProfile(name, hero_id, (), {})
        for hero_id, name in sorted(HERO_NAMES_BY_ID.items())
        if hero_id not in TAGGED_HERO_IDS
    ),
]

HERO_BY_KEY = {
    key: hero
    for hero in HERO_REGISTRY
    for key in (normalize_hero_name(hero.name), *(normalize_hero_name(alias) for alias in hero.aliases))
}
HERO_BY_ID = {hero.hero_id: hero for hero in HERO_REGISTRY}


def parse_draft(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def hero_names_from_ids(hero_ids: list[int]) -> list[str]:
    return [
        hero.name if (hero := HERO_BY_ID.get(hero_id)) else HERO_NAMES_BY_ID.get(hero_id, f"Hero {hero_id}")
        for hero_id in hero_ids
    ]


def draft_criteria(
    team_a_heroes: list[str],
    team_b_heroes: list[str],
    hero_stats: HeroStatsDataset | None = None,
    team_a_hero_ids: list[int] | None = None,
    team_b_hero_ids: list[int] | None = None,
) -> tuple[list[Criterion], list[str]]:
    if not team_a_heroes and not team_b_heroes:
        return [], []

    team_a = _resolve_heroes(team_a_heroes)
    team_b = _resolve_heroes(team_b_heroes)
    unknown = [*team_a.unknown, *team_b.unknown]

    criteria = [
        _tag_criterion("draft_teamfight", "Драфт: драки 5 на 5", "teamfight", 0.16, team_a.heroes, team_b.heroes),
        _tag_criterion("draft_control", "Драфт: контроль и инициация", "control", 0.13, team_a.heroes, team_b.heroes, partner_tag="initiation"),
        _tag_criterion("draft_tempo", "Драфт: темп и давление на линиях", "tempo", 0.12, team_a.heroes, team_b.heroes, partner_tag="lane_pressure"),
        _tag_criterion("draft_scaling", "Драфт: сила в лейте", "scaling", 0.12, team_a.heroes, team_b.heroes),
        _tag_criterion("draft_objectives", "Драфт: Рошан и объекты", "roshan", 0.10, team_a.heroes, team_b.heroes, partner_tag="push"),
        _save_sustain_criterion(team_a.heroes, team_b.heroes),
        _tag_criterion("draft_high_ground", "Драфт: защита базы", "high_ground", 0.07, team_a.heroes, team_b.heroes, partner_tag="wave_clear"),
        _counter_criterion(team_a.heroes, team_b.heroes),
        _draft_completeness_criterion(team_a_heroes, team_b_heroes, unknown),
    ]
    stats_a_ids = team_a_hero_ids or [hero.hero_id for hero in team_a.heroes]
    stats_b_ids = team_b_hero_ids or [hero.hero_id for hero in team_b.heroes]
    stats_criteria, stats_notes = hero_stats_criteria(stats_a_ids, stats_b_ids, hero_stats)
    criteria.extend(stats_criteria)
    notes = []
    if unknown:
        notes.append(f"Не удалось распознать героев в драфте: {', '.join(unknown)}.")
    if len(team_a.heroes) < 5 or len(team_b.heroes) < 5:
        notes.append("Драфт учтён частично: для полного анализа нужно по 5 героев через запятую у каждой команды.")
    notes.extend(stats_notes)
    return criteria, notes


@dataclass(frozen=True)
class ResolvedDraft:
    heroes: list[HeroProfile]
    unknown: list[str]


def _resolve_heroes(names: list[str]) -> ResolvedDraft:
    heroes: list[HeroProfile] = []
    unknown: list[str] = []
    for name in names:
        hero = HERO_BY_KEY.get(normalize_hero_name(name))
        if hero:
            heroes.append(hero)
        else:
            unknown.append(name)
    return ResolvedDraft(heroes=heroes, unknown=unknown)


def _tag_criterion(
    key: str,
    label: str,
    tag: str,
    weight: float,
    team_a: list[HeroProfile],
    team_b: list[HeroProfile],
    partner_tag: str | None = None,
) -> Criterion:
    a_score = _draft_tag_score(team_a, tag, partner_tag)
    b_score = _draft_tag_score(team_b, tag, partner_tag)
    return Criterion(
        key=key,
        label=label,
        weight=weight,
        advantage=clamp((a_score - b_score) / 0.45, -1.0, 1.0),
        team_a_percent=a_score * 100,
        team_b_percent=b_score * 100,
        explanation=_tag_explanation(tag, partner_tag),
        available=bool(team_a and team_b),
    )


def _draft_tag_score(heroes: list[HeroProfile], tag: str, partner_tag: str | None = None) -> float:
    if not heroes:
        return 0.5
    if not any(hero.tags for hero in heroes):
        return 0.5
    primary = sum(hero.tags.get(tag, 0.0) for hero in heroes) / 2.2
    partner = 0.0
    if partner_tag:
        partner = sum(hero.tags.get(partner_tag, 0.0) for hero in heroes) / 3.2
    coverage = len([hero for hero in heroes if hero.tags.get(tag, 0.0) or (partner_tag and hero.tags.get(partner_tag, 0.0))])
    coverage_bonus = min(0.18, coverage * 0.035)
    return clamp(primary + partner + coverage_bonus, 0.0, 1.0)


def _save_sustain_criterion(team_a: list[HeroProfile], team_b: list[HeroProfile]) -> Criterion:
    a_score, a_parts = _save_sustain_score(team_a)
    b_score, b_parts = _save_sustain_score(team_b)
    return Criterion(
        key="draft_save_sustain",
        label="Драфт: сейвы и выживаемость",
        weight=0.08,
        advantage=clamp((a_score - b_score) / 0.38, -1.0, 1.0),
        team_a_percent=a_score * 100,
        team_b_percent=b_score * 100,
        explanation=(
            "Считает не один общий тег, а четыре слоя: прямые сейвы, лечение/восстановление, "
            f"живучесть фронтлайна и возможность пережить инициацию. A: {a_parts}; B: {b_parts}."
        ),
        available=bool(team_a and team_b),
    )


def _save_sustain_score(heroes: list[HeroProfile]) -> tuple[float, str]:
    if not heroes:
        return 0.5, "нет героев"
    save = _tag_sum(heroes, "save") / 1.7
    sustain = _tag_sum(heroes, "sustain") / 2.1
    durability = _tag_sum(heroes, "durability") / 2.3
    counter_initiation = _tag_sum(heroes, "counter_initiation") / 1.8
    coverage = sum(
        1
        for hero in heroes
        if hero.tags.get("save", 0.0)
        or hero.tags.get("sustain", 0.0)
        or hero.tags.get("durability", 0.0)
        or hero.tags.get("counter_initiation", 0.0)
    )
    coverage_bonus = min(0.16, coverage * 0.035)
    score = clamp(save * 0.36 + sustain * 0.25 + durability * 0.24 + counter_initiation * 0.15 + coverage_bonus, 0.0, 1.0)
    contributors = _top_tag_contributors(heroes, ("save", "sustain", "durability", "counter_initiation"))
    detail = "ключевые герои: " + ", ".join(contributors[:3]) if contributors else "явных сейвов мало"
    return score, detail


def _tag_sum(heroes: list[HeroProfile], tag: str) -> float:
    return sum(hero.tags.get(tag, 0.0) for hero in heroes)


def _top_tag_contributors(heroes: list[HeroProfile], tags: tuple[str, ...]) -> list[str]:
    scored = [
        (sum(hero.tags.get(tag, 0.0) for tag in tags), hero.name)
        for hero in heroes
    ]
    return [name for score, name in sorted(scored, reverse=True) if score > 0]


def _counter_criterion(team_a: list[HeroProfile], team_b: list[HeroProfile]) -> Criterion:
    a_result = _counter_result(team_a, team_b)
    b_result = _counter_result(team_b, team_a)
    a_score = clamp(0.5 + a_result.score * 0.12, 0.0, 1.0)
    b_score = clamp(0.5 + b_result.score * 0.12, 0.0, 1.0)
    return Criterion(
        key="draft_counters",
        label="Драфт: контрпики",
        weight=0.10,
        advantage=clamp((a_score - b_score) / 0.35, -1.0, 1.0),
        team_a_percent=a_score * 100,
        team_b_percent=b_score * 100,
        explanation=(
            "Считает конкретные пары герой-против-героя, а не общий стиль драфта. "
            f"A мешает: {a_result.summary}; B мешает: {b_result.summary}."
        ),
        available=bool(team_a and team_b),
    )


@dataclass(frozen=True)
class CounterResult:
    score: float
    summary: str


COUNTER_MATCHUPS: dict[str, dict[str, tuple[float, str]]] = {
    "Axe": {
        "Dazzle": (1.0, "ломает Shallow Grave через Culling Blade"),
        "Phantom Lancer": (0.8, "наказывает иллюзии и плотный заход"),
        "Troll Warlord": (0.5, "может добивать сквозь Battle Trance timing"),
    },
    "Ancient Apparition": {
        "Dazzle": (1.0, "Ice Blast режет лечение и сейвы"),
        "Necrophos": (0.9, "Ice Blast ломает лечение"),
        "Alchemist": (0.8, "снижает ценность регена"),
        "Huskar": (0.9, "запрещает играть через низкое здоровье"),
        "Io": (0.7, "режет лечение связки"),
    },
    "Bloodseeker": {
        "Pangolier": (0.9, "Rupture ограничивает Rolling Thunder"),
        "Slark": (0.6, "видит низкое здоровье и давит темпом"),
        "Storm Spirit": (0.5, "наказывает длинные перемещения"),
    },
    "Doom": {
        "Storm Spirit": (0.9, "выключает мобильного кора"),
        "Morphling": (0.8, "выключает кнопки выживания"),
        "Puck": (0.8, "лишает эскейпа"),
        "Omniknight": (0.7, "выключает ключевой сейв"),
        "Oracle": (0.7, "выключает ключевой сейв"),
    },
    "Disruptor": {
        "Anti-Mage": (0.8, "Glimpse возвращает после прыжка"),
        "Storm Spirit": (0.8, "Static Storm ловит мобильного героя"),
        "Puck": (0.7, "Static Storm ограничивает эскейп"),
        "Queen of Pain": (0.6, "Glimpse наказывает блинк"),
    },
    "Faceless Void": {
        "Sniper": (0.7, "Chronosphere достаёт дальнего кора"),
        "Drow Ranger": (0.7, "Chronosphere выключает позиционку"),
        "Templar Assassin": (0.5, "ловит героя без сейва"),
    },
    "Legion Commander": {
        "Oracle": (0.7, "быстрый Duel заставляет тратить сейв"),
        "Io": (0.6, "ловит связку до Relocate"),
        "Puck": (0.6, "моментальный Duel после контроля"),
    },
    "Lion": {
        "Puck": (0.7, "много мгновенного контроля"),
        "Storm Spirit": (0.7, "мгновенный hex против мобильности"),
        "Anti-Mage": (0.6, "мгновенный контроль до Blink"),
    },
    "Nyx Assassin": {
        "Storm Spirit": (0.8, "Mana Burn и Carapace против спеллов"),
        "Leshrac": (0.8, "Carapace ловит постоянный урон"),
        "Puck": (0.6, "Carapace наказывает прокаст"),
    },
    "Omniknight": {
        "Axe": (0.7, "сейвы и диспелы снижают ценность Call"),
        "Legion Commander": (0.8, "Purification/Guardian Angel помогают пережить Duel"),
    },
    "Oracle": {
        "Faceless Void": (0.8, "False Promise спасает цель Chronosphere"),
        "Legion Commander": (0.8, "False Promise сбивает ценность Duel"),
        "Axe": (0.5, "может спасти до добивания"),
    },
    "Phoenix": {
        "Faceless Void": (0.6, "Supernova усложняет затяжную драку"),
        "Phantom Lancer": (0.5, "магический AoE против иллюзий"),
    },
    "Shadow Demon": {
        "Luna": (0.8, "Disruption ломает фокус и создаёт сильные иллюзии"),
        "Morphling": (0.8, "Disruption сейвит и наказывает статами"),
        "Legion Commander": (0.7, "Disruption сбивает Duel timing"),
    },
    "Shadow Shaman": {
        "Storm Spirit": (0.6, "длинный контроль до мобильности"),
        "Puck": (0.6, "длинный контроль после прыжка"),
    },
    "Slardar": {
        "Riki": (0.6, "Corrosive Haze помогает видеть цель"),
        "Templar Assassin": (0.7, "минус броня и вижн ломают Refraction"),
        "Phantom Assassin": (0.6, "минус броня ускоряет убийство"),
    },
    "Storm Spirit": {
        "Sniper": (0.8, "достаёт дальнего кора"),
        "Drow Ranger": (0.7, "ломает позиционку"),
    },
    "Tinker": {
        "Phantom Lancer": (0.6, "массовый магический урон по иллюзиям"),
        "Naga Siren": (0.6, "зачистка иллюзий и линий"),
    },
    "Winter Wyvern": {
        "Faceless Void": (0.7, "Cold Embrace спасает от физического фокуса"),
        "Phantom Lancer": (0.7, "Winter's Curse наказывает плотную пачку"),
        "Naga Siren": (0.6, "Winter's Curse наказывает иллюзии"),
    },
}


def _draft_completeness_criterion(
    team_a_raw: list[str],
    team_b_raw: list[str],
    unknown: list[str],
) -> Criterion:
    expected_slots = max(len(team_a_raw), len(team_b_raw), 5)
    known_a = len(team_a_raw)
    known_b = len(team_b_raw)
    completeness = (known_a + known_b - len(unknown)) / (expected_slots * 2)
    completeness = clamp(completeness, 0.0, 1.0)
    return Criterion(
        key="draft_completeness",
        label="Информация по драфту",
        weight=0.04,
        advantage=0.0,
        team_a_percent=completeness * 100,
        team_b_percent=completeness * 100,
        explanation=(
            f"Распознано героев: {known_a + known_b - len(unknown)} из {expected_slots * 2}. "
            "Если драфт неполный или часть героев не распознана, уверенность прогноза ниже."
        ),
        available=completeness >= 0.8,
    )


def _counter_result(attackers: list[HeroProfile], defenders: list[HeroProfile]) -> CounterResult:
    defender_names = {hero.name for hero in defenders}
    hits: list[tuple[float, str]] = []
    for attacker in attackers:
        matrix = COUNTER_MATCHUPS.get(attacker.name, {})
        for defender in defenders:
            weighted = matrix.get(defender.name)
            if weighted:
                weight, reason = weighted
                hits.append((weight, f"{attacker.name} против {defender.name}: {reason}"))
        for countered in attacker.counters:
            if countered in defender_names:
                hits.append((0.55, f"{attacker.name} имеет общий контрпик против {countered}"))
    if not hits:
        return CounterResult(score=0.0, summary="сильных прямых контрпиков не найдено")
    hits.sort(reverse=True, key=lambda item: item[0])
    score = sum(weight for weight, _reason in hits[:5])
    summary = "; ".join(reason for _weight, reason in hits[:3])
    return CounterResult(score=score, summary=summary)


def _tag_explanation(tag: str, partner_tag: str | None) -> str:
    labels = {
        "teamfight": "Оценивает надёжность инструментов для драк 5 на 5.",
        "control": "Оценивает станы, инициацию и способность начинать драки.",
        "tempo": "Оценивает раннее давление и способность играть быстро.",
        "scaling": "Оценивает силу главного условия победы в поздней игре.",
        "roshan": "Оценивает способность забирать Рошана и превращать преимущество в вышки.",
        "save": "Оценивает сейвы, лечение и возможность перезапускать драки.",
        "high_ground": "Оценивает зачистку крипов и защиту базы.",
    }
    base = labels.get(tag, "Оценивает силу выбранного свойства драфта.")
    if partner_tag:
        return f"{base} Также учитывает близкий параметр: {_partner_tag_ru(partner_tag)}."
    return base


def _partner_tag_ru(tag: str) -> str:
    return {
        "initiation": "инициация",
        "lane_pressure": "давление на линиях",
        "push": "пуш",
        "sustain": "выживаемость",
        "wave_clear": "зачистка крипов",
    }.get(tag, tag.replace("_", " "))

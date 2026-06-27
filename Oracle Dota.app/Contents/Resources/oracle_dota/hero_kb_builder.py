"""Генерация hero knowledge base из собранной базы матчей.

Из агрегатов матчей честно выводимы:
- сила героя в целом (винрейт), ранняя/поздняя сила (винрейт в коротких/длинных
  играх), скейлинг (разница поздней и ранней силы);
- роли (по разметке игроков, если есть);
- синергия (частые союзники с высоким совместным винрейтом);
- контрпики и уязвимости (матчап-винрейт против героев противоположной стороны).

Боевые свойства (teamfight, save, disable, инициация и т.п.) из агрегатов матчей
не выводимы без событийных данных — они остаются нейтральными (0.5). Зато поля
выше нормируются по перцентилям, чтобы дать осмысленный разброс между героями.
"""

from __future__ import annotations

import glob
import gzip
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

from .draft import HERO_NAMES_BY_ID

SHORT_GAME_SECONDS = 1920  # < 32 мин — ранняя игра
LONG_GAME_SECONDS = 2520   # > 42 мин — поздняя игра
MIN_HERO_GAMES = 20
MIN_PAIR_GAMES = 25
PRIOR = 25.0  # шринкедж винрейтов к 0.5


def build_hero_kb_from_matches(
    matches: Iterable[Any],
    *,
    combat: dict[int, dict[str, float]] | None = None,
    kit: dict[int, dict[str, float]] | None = None,
    roles_override: dict[int, Counter] | None = None,
) -> dict[str, Any]:
    combat = combat or {}
    kit = kit or {}
    roles_override = roles_override or {}
    games: dict[int, int] = defaultdict(int)
    wins: dict[int, float] = defaultdict(float)
    short_g: dict[int, int] = defaultdict(int)
    short_w: dict[int, float] = defaultdict(float)
    long_g: dict[int, int] = defaultdict(int)
    long_w: dict[int, float] = defaultdict(float)
    syn_g: dict[tuple[int, int], int] = defaultdict(int)
    syn_w: dict[tuple[int, int], float] = defaultdict(float)
    mu_g: dict[tuple[int, int], int] = defaultdict(int)
    mu_w: dict[tuple[int, int], float] = defaultdict(float)
    roles: dict[int, Counter] = defaultdict(Counter)
    total_matches = 0

    for match in matches:
        radiant, dire = _draft_sides(match)
        if len(radiant) != 5 or len(dire) != 5:
            continue
        radiant_win = _radiant_win(match)
        if radiant_win is None:
            continue
        total_matches += 1
        duration = int(getattr(match, "duration", 0) or 0)
        for heroes, won in ((radiant, radiant_win), (dire, not radiant_win)):
            win = 1.0 if won else 0.0
            for hero in heroes:
                games[hero] += 1
                wins[hero] += win
                if 0 < duration < SHORT_GAME_SECONDS:
                    short_g[hero] += 1
                    short_w[hero] += win
                elif duration > LONG_GAME_SECONDS:
                    long_g[hero] += 1
                    long_w[hero] += win
            for a, b in combinations(sorted(heroes), 2):
                syn_g[(a, b)] += 1
                syn_w[(a, b)] += win
        for r in radiant:
            for d in dire:
                mu_g[(r, d)] += 1
                mu_w[(r, d)] += 1.0 if radiant_win else 0.0
                mu_g[(d, r)] += 1
                mu_w[(d, r)] += 0.0 if radiant_win else 1.0
        _collect_roles(match, radiant, dire, roles)

    # Сырые метрики по героям, затем нормировка по перцентилям.
    hero_ids = [h for h in games if games[h] >= MIN_HERO_GAMES and h in HERO_NAMES_BY_ID]
    wr = {h: _shrunk(games[h], wins[h]) for h in hero_ids}
    early_raw = {h: _shrunk(short_g[h], short_w[h]) for h in hero_ids}
    late_raw = {h: _shrunk(long_g[h], long_w[h]) for h in hero_ids}
    scaling_raw = {h: late_raw[h] - early_raw[h] for h in hero_ids}

    strength = _percentile_rank(wr)
    early = _percentile_rank(early_raw)
    late = _percentile_rank(late_raw)
    scaling = _percentile_rank(scaling_raw)

    heroes_out: dict[str, Any] = {}
    for hero in hero_ids:
        name = HERO_NAMES_BY_ID[hero]
        partners = _top_partners(hero, syn_g, syn_w)
        counters = _top_matchups(hero, mu_g, mu_w, beats=True)
        vulnerable = _top_matchups(hero, mu_g, mu_w, beats=False)
        possible_roles, preferred_roles = _roles(roles_override.get(hero) or roles.get(hero))
        entry = {
            "hero_id": hero,
            "possible_roles": possible_roles,
            "preferred_roles": preferred_roles,
            "damage_type": "mixed",
            # сила/скейл — из винрейта и длительности:
            "lane_strength": round(strength[hero], 3),
            "mid_game": round(strength[hero], 3),
            "early_game": round(early[hero], 3),
            "late_game": round(late[hero], 3),
            "scaling": round(scaling[hero], 3),
            "tempo": round(early[hero], 3),
            "common_lane_partners": [HERO_NAMES_BY_ID.get(p, str(p)) for p in partners],
            "common_counters": [HERO_NAMES_BY_ID.get(c, str(c)) for c in counters],
            "vulnerable_against": [HERO_NAMES_BY_ID.get(v, str(v)) for v in vulnerable],
            # по умолчанию нейтрально; ниже перекрываем боевыми и кит-свойствами:
            "teamfight": 0.5, "pickoff": 0.5, "push": 0.5, "roshan": 0.5,
            "wave_clear": 0.5, "tower_damage": 0.5, "burst_damage": 0.5,
            "sustain": 0.5, "save": 0.5, "disable": 0.5, "initiation": 0.5,
            "counter_initiation": 0.5, "bkb_piercing_control": 0.5, "dispel": 0.5,
            "mobility": 0.5, "greediness": 0.5,
            "win_rate": round(wr[hero], 4),
            "games": games[hero],
        }
        # Боевой перфоманс из raw (teamfight/pickoff/push/sustain/burst/wave_clear)
        entry.update(combat.get(hero, {}))
        # Кит-механика из dotaconstants (disable/save/dispel/mobility/initiation/bkb)
        entry.update(kit.get(hero, {}))
        heroes_out[name] = entry

    return {
        "meta": {
            "source": "pro_database",
            "matches_used": total_matches,
            "heroes": len(heroes_out),
            "note": "Поля силы/скейла/синергии/контрпиков выведены из матчей; боевые свойства нейтральны.",
        },
        "heroes": heroes_out,
    }


# ---------------------------------------------------------------------------
# Кит-свойства из dotaconstants (механика способностей героя)
# ---------------------------------------------------------------------------

_DISABLE_KW = ("stun", "hex", "root", "ensnar", "leash", "silence", "taunt", "sleep",
               "banish", "cyclone", "fear", "immobil", "entangle", "freez", "trap")
_SAVE_KW = ("heal", "restore", "shield", "barrier", "invulnerab", "spell immun",
            "shallow grave", "borrowed time", "guardian angel", "false promise", "repel")
_DISPEL_KW = ("dispel", "purge", "cleanse", "strong dispel")
_MOBILITY_KW = ("blink", "leap", "dash", "charge", "teleport", "phase", "skewer",
                "pounce", "waveform", "relocate", "swap")


def derive_kit_traits(constants_dir: str | Path) -> dict[int, dict[str, float]]:
    """Боевые кит-свойства героев из статической базы способностей dotaconstants.

    Возвращает {hero_id: {disable, save, dispel, mobility, initiation,
    counter_initiation, bkb_piercing_control}} в диапазоне 0..1.
    """
    base = Path(constants_dir)
    try:
        hero_abilities = json.loads((base / "hero_abilities.json").read_text(encoding="utf-8"))
        abilities = json.loads((base / "abilities.json").read_text(encoding="utf-8"))
        heroes = json.loads((base / "heroes.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    npc_to_id = {info.get("name"): int(hid) for hid, info in heroes.items() if info.get("name")}

    out: dict[int, dict[str, float]] = {}
    for npc_name, data in hero_abilities.items():
        hero_id = npc_to_id.get(npc_name)
        if not hero_id:
            continue
        flags = {"disable": False, "save": False, "dispel": False, "mobility": False,
                 "bkb_disable": False, "aoe_disable": False}
        ability_keys = data.get("abilities", []) if isinstance(data, dict) else []
        for ability_key in ability_keys:
            if not isinstance(ability_key, str):
                continue
            if ability_key.startswith("generic") or ability_key.endswith("_empty"):
                continue
            ability = abilities.get(ability_key)
            if not isinstance(ability, dict):
                continue
            blob = " ".join([
                str(ability.get("dname", "")),
                str(ability.get("desc", "")),
                " ".join(a.get("key", "") for a in ability.get("attrib", []) if isinstance(a, dict)),
            ]).lower()
            target = " ".join(_as_list(ability.get("target_team"))).lower()
            is_disable = any(kw in blob for kw in _DISABLE_KW)
            if is_disable:
                flags["disable"] = True
                if str(ability.get("bkbpierce", "")).lower() == "yes":
                    flags["bkb_disable"] = True
                if "area" in blob or "radius" in blob or "aoe" in blob:
                    flags["aoe_disable"] = True
            if any(kw in blob for kw in _SAVE_KW) and ("allied" in target or "both" in target or "friendly" in target):
                flags["save"] = True
            if any(kw in blob for kw in _DISPEL_KW):
                flags["dispel"] = True
            if any(kw in blob for kw in _MOBILITY_KW):
                flags["mobility"] = True
        out[hero_id] = {
            "disable": 0.85 if flags["disable"] else 0.2,
            "save": 0.85 if flags["save"] else 0.2,
            "dispel": 0.8 if flags["dispel"] else 0.25,
            "mobility": 0.8 if flags["mobility"] else 0.3,
            "bkb_piercing_control": 0.85 if flags["bkb_disable"] else 0.25,
            "initiation": 0.8 if (flags["disable"] and (flags["mobility"] or flags["aoe_disable"])) else 0.3,
            "counter_initiation": 0.75 if (flags["save"] or flags["aoe_disable"]) else 0.3,
        }
    return out


# ---------------------------------------------------------------------------
# Боевые перфоманс-свойства из распарсенных raw-матчей
# ---------------------------------------------------------------------------


def derive_combat_from_raw(
    raw_dir: str | Path, sample: int | None = 8000
) -> tuple[dict[int, dict[str, float]], dict[int, Counter]]:
    """Перфоманс-свойства + роли героев из событийных полей raw.

    Возвращает (combat, roles):
    - combat[hero_id] = {teamfight, pickoff, push, tower_damage, sustain,
      burst_damage, wave_clear} в 0..1 (перцентильная нормировка между героями);
    - roles[hero_id]  = Counter ролей (carry/mid/offlane/soft_support/hard_support),
      определённых по нетворту и lane_role внутри каждой команды.
    """
    files = sorted(glob.glob(str(Path(raw_dir) / "opendota" / "*.json.gz"))) + \
        sorted(glob.glob(str(Path(raw_dir) / "opendota" / "*.json")))
    if sample:
        files = files[:sample]
    games: dict[int, int] = defaultdict(int)
    tf_impact: dict[int, float] = defaultdict(float)
    pickoff: dict[int, float] = defaultdict(float)
    tower: dict[int, float] = defaultdict(float)
    healing: dict[int, float] = defaultdict(float)
    hero_dmg: dict[int, float] = defaultdict(float)
    last_hits: dict[int, float] = defaultdict(float)
    roles: dict[int, Counter] = defaultdict(Counter)

    for path in files:
        match = _read_json_maybe_gz(path)
        if not isinstance(match, dict):
            continue
        players = match.get("players")
        teamfights = match.get("teamfights")
        if not isinstance(players, list) or teamfights is None:
            continue  # не распарсен — пропускаем
        windows = [(tf.get("start", 0), tf.get("end", 0)) for tf in teamfights if isinstance(tf, dict)]
        for lo, hi in ((0, 128), (128, 256)):
            team = [p for p in players if isinstance(p, dict) and lo <= int(p.get("player_slot", 0) or 0) < hi]
            _assign_team_roles(team, roles)
        for idx, player in enumerate(players):
            if not isinstance(player, dict):
                continue
            hero_id = int(player.get("hero_id", 0) or 0)
            if hero_id <= 0:
                continue
            games[hero_id] += 1
            tower[hero_id] += float(player.get("tower_damage", 0) or 0)
            healing[hero_id] += float(player.get("hero_healing", 0) or 0)
            hero_dmg[hero_id] += float(player.get("hero_damage", 0) or 0)
            lh_t = player.get("lh_t") or []
            last_hits[hero_id] += float(lh_t[-1]) if lh_t else float(player.get("last_hits", 0) or 0)
            for tf in teamfights:
                tf_players = tf.get("players") if isinstance(tf, dict) else None
                if isinstance(tf_players, list) and idx < len(tf_players) and isinstance(tf_players[idx], dict):
                    tf_impact[hero_id] += float(tf_players[idx].get("damage", 0) or 0)
                    tf_impact[hero_id] += float(tf_players[idx].get("healing", 0) or 0)
            kills_log = player.get("kills_log") or []
            for kill in kills_log:
                t = kill.get("time", 0) if isinstance(kill, dict) else 0
                if not any(start <= t <= end for start, end in windows):
                    pickoff[hero_id] += 1

    def per_game(store: dict[int, float]) -> dict[int, float]:
        return {h: store[h] / games[h] for h in games if games[h] > 0}

    teamfight = _percentile_rank(per_game(tf_impact))
    pickoff_n = _percentile_rank(per_game(pickoff))
    push = _percentile_rank(per_game(tower))
    sustain = _percentile_rank(per_game(healing))
    burst = _percentile_rank(per_game(hero_dmg))
    wave = _percentile_rank(per_game(last_hits))

    out: dict[int, dict[str, float]] = {}
    for hero_id in games:
        if games[hero_id] < 15:
            continue
        out[hero_id] = {
            "teamfight": round(teamfight.get(hero_id, 0.5), 3),
            "pickoff": round(pickoff_n.get(hero_id, 0.5), 3),
            "push": round(push.get(hero_id, 0.5), 3),
            "tower_damage": round(push.get(hero_id, 0.5), 3),
            "sustain": round(sustain.get(hero_id, 0.5), 3),
            "burst_damage": round(burst.get(hero_id, 0.5), 3),
            "wave_clear": round(wave.get(hero_id, 0.5), 3),
        }
    return out, roles


def _assign_team_roles(team: list[dict], roles: dict[int, Counter]) -> None:
    entries: list[tuple[int, float, int]] = []
    for player in team:
        hero_id = int(player.get("hero_id", 0) or 0)
        if hero_id <= 0:
            continue
        gold_t = player.get("gold_t") or []
        farm = float(player.get("net_worth") or player.get("total_gold") or (gold_t[-1] if gold_t else 0) or 0)
        lane_role = int(player.get("lane_role", 0) or 0)
        entries.append((hero_id, farm, lane_role))
    if len(entries) != 5:
        return
    by_farm = sorted(entries, key=lambda e: e[1], reverse=True)
    cores, supports = by_farm[:3], by_farm[3:]
    mids = [e for e in cores if e[2] == 2]
    mid = mids[0] if len(mids) == 1 else cores[1]
    other_cores = sorted([e for e in cores if e is not mid], key=lambda e: e[1], reverse=True)
    supports = sorted(supports, key=lambda e: e[1], reverse=True)
    assigned = {
        mid[0]: "mid",
        other_cores[0][0]: "carry",
        other_cores[1][0]: "offlane",
        supports[0][0]: "soft_support",
        supports[1][0]: "hard_support",
    }
    for hero_id, role in assigned.items():
        roles[hero_id][role] += 1


def _read_json_maybe_gz(path: str) -> Any:
    try:
        if path.endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                return json.load(handle)
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def _as_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    if value is None:
        return []
    return [str(value)]


def save_hero_kb(payload: dict[str, Any], output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


# --- helpers ---------------------------------------------------------------


def _draft_sides(match: Any) -> tuple[list[int], list[int]]:
    draft = getattr(match, "final_draft", None) or {}
    radiant = [int(h) for h in (draft.get("radiant") or []) if h]
    dire = [int(h) for h in (draft.get("dire") or []) if h]
    return radiant, dire


def _radiant_win(match: Any) -> bool | None:
    if getattr(match, "radiant_win", None) is not None:
        return bool(match.radiant_win)
    side = getattr(match, "winner_side", None)
    if side in ("radiant", "dire"):
        return side == "radiant"
    return None


def _collect_roles(match: Any, radiant: list[int], dire: list[int], roles: dict[int, Counter]) -> None:
    radiant_set, dire_set = set(radiant), set(dire)
    for player in getattr(match, "players", None) or []:
        hero_id = getattr(player, "hero_id", None)
        role = getattr(player, "role", None)
        if hero_id and role and (hero_id in radiant_set or hero_id in dire_set):
            roles[int(hero_id)][str(role)] += 1


def _roles(counter: Counter | None) -> tuple[list[str], list[str]]:
    default = ["carry", "mid", "offlane", "soft_support", "hard_support"]
    if not counter:
        return default, []
    ordered = [role for role, _ in counter.most_common()]
    total = sum(counter.values())
    preferred = [role for role, n in counter.most_common() if n >= max(1, total * 0.2)][:2]
    return ordered or default, preferred


def _top_partners(hero: int, syn_g: dict, syn_w: dict, top: int = 3) -> list[int]:
    scored: list[tuple[float, int]] = []
    for (a, b), g in syn_g.items():
        if g < MIN_PAIR_GAMES or hero not in (a, b):
            continue
        partner = b if a == hero else a
        scored.append((_shrunk(g, syn_w[(a, b)]), partner))
    scored.sort(reverse=True)
    return [partner for _wr, partner in scored[:top]]


def _top_matchups(hero: int, mu_g: dict, mu_w: dict, *, beats: bool, top: int = 3) -> list[int]:
    scored: list[tuple[float, int]] = []
    for (a, b), g in mu_g.items():
        if a != hero or g < MIN_PAIR_GAMES:
            continue
        scored.append((_shrunk(g, mu_w[(a, b)]), b))
    scored.sort(reverse=not beats)  # beats -> highest winrate first; vulnerable -> lowest
    if beats:
        return [b for wr, b in scored[:top] if wr >= 0.53]
    return [b for wr, b in scored[:top] if wr <= 0.47]


def _shrunk(games: int, wins: float) -> float:
    denom = games + PRIOR
    return (wins + PRIOR * 0.5) / denom if denom > 0 else 0.5


def _percentile_rank(values: dict[int, float]) -> dict[int, float]:
    if not values:
        return {}
    ordered = sorted(values.items(), key=lambda kv: kv[1])
    n = len(ordered)
    if n == 1:
        return {ordered[0][0]: 0.5}
    return {hero: round(idx / (n - 1), 4) for idx, (hero, _value) in enumerate(ordered)}

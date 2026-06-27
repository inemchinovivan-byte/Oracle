from __future__ import annotations

from .models import MatchRecord, TeamProfile


def demo_team_a() -> TeamProfile:
    return TeamProfile(
        team_id=1,
        name="Aurora Example",
        matches=[
            MatchRecord(1001, 1, "Aurora Example", 2, "Nova Example", True, True, 2050, 1_800_000_001),
            MatchRecord(1002, 1, "Aurora Example", 3, "Zenith Example", False, False, 2920, 1_800_000_101),
            MatchRecord(1003, 1, "Aurora Example", 4, "Orbit Example", True, True, 2440, 1_800_000_201),
            MatchRecord(1004, 1, "Aurora Example", 5, "Vector Example", False, True, 2110, 1_800_000_301),
            MatchRecord(1005, 1, "Aurora Example", 2, "Nova Example", True, False, 3180, 1_800_000_401),
            MatchRecord(1006, 1, "Aurora Example", 6, "Pulse Example", False, True, 2360, 1_800_000_501),
            MatchRecord(1007, 1, "Aurora Example", 7, "Echo Example", True, True, 2240, 1_800_000_601),
            MatchRecord(1008, 1, "Aurora Example", 8, "Rift Example", False, False, 2700, 1_800_000_701),
            MatchRecord(1009, 1, "Aurora Example", 9, "Atlas Example", True, True, 1980, 1_800_000_801),
            MatchRecord(1010, 1, "Aurora Example", 10, "Crown Example", False, True, 2510, 1_800_000_901),
        ],
    )


def demo_team_b() -> TeamProfile:
    return TeamProfile(
        team_id=2,
        name="Nova Example",
        matches=[
            MatchRecord(2001, 2, "Nova Example", 1, "Aurora Example", False, False, 2050, 1_800_000_001),
            MatchRecord(2002, 2, "Nova Example", 11, "Signal Example", True, True, 2330, 1_800_000_111),
            MatchRecord(2003, 2, "Nova Example", 12, "Cobalt Example", False, False, 2850, 1_800_000_211),
            MatchRecord(2004, 2, "Nova Example", 13, "Helix Example", True, True, 2640, 1_800_000_311),
            MatchRecord(2005, 2, "Nova Example", 1, "Aurora Example", False, True, 3180, 1_800_000_401),
            MatchRecord(2006, 2, "Nova Example", 14, "Delta Example", True, False, 3020, 1_800_000_511),
            MatchRecord(2007, 2, "Nova Example", 15, "Ember Example", False, False, 2210, 1_800_000_611),
            MatchRecord(2008, 2, "Nova Example", 16, "Frost Example", True, True, 2470, 1_800_000_711),
            MatchRecord(2009, 2, "Nova Example", 17, "Ion Example", False, True, 2590, 1_800_000_811),
            MatchRecord(2010, 2, "Nova Example", 18, "Jade Example", True, False, 2760, 1_800_000_911),
        ],
    )

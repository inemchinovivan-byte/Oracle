from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..features import weighted_win_rate
from ..models import TeamProfile


@dataclass(frozen=True)
class BaselinePrediction:
    probability_a: float | None
    probability_b: float | None
    confidence: str
    available: bool
    unavailable_reasons: list[str]
    warnings: list[str]
    model_name: str
    model_version: str
    features_used: list[str]
    features_excluded_due_to_missing_data: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


class MarketBaselineModel:
    model_name = "MarketBaselineModel"
    model_version = "market-baseline-v1"

    def predict(self, no_vig_probability_a: float | None) -> BaselinePrediction:
        if no_vig_probability_a is None:
            return BaselinePrediction(None, None, "unavailable", False, ["Рынок недоступен. Сравнение с коэффициентами не выполнено."], ["Не подставляем 50/50 как рыночную вероятность."], self.model_name, self.model_version, [], ["market_probability"])
        return BaselinePrediction(no_vig_probability_a, 1 - no_vig_probability_a, "market", True, [], [], self.model_name, self.model_version, ["no_vig_market_probability"])


class RecentFormBaselineModel:
    model_name = "RecentFormBaselineModel"
    model_version = "recent-form-v1"

    def predict(self, team_a: TeamProfile, team_b: TeamProfile, min_matches: int = 5) -> BaselinePrediction:
        if len(team_a.matches) < min_matches or len(team_b.matches) < min_matches:
            return BaselinePrediction(None, None, "low", False, ["Недостаточно матчей формы."], ["Recent form baseline недоступен без минимальной истории."], self.model_name, self.model_version, [], ["recent_form"])
        a = weighted_win_rate(team_a.matches[:20])
        b = weighted_win_rate(team_b.matches[:20])
        probability = max(0.35, min(0.65, 0.5 + (a - b) * 0.35))
        return BaselinePrediction(probability, 1 - probability, "medium", True, [], [], self.model_name, self.model_version, ["recent_winrate_diff"])

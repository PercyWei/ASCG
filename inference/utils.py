from enum import Enum


class StrategyCategory(Enum):
    LOGIT = 'logit'
    PROB = 'prob'

    @staticmethod
    def get_strategy_category(strategy: str) -> "StrategyCategory":
        if strategy.startswith('logit'):
            return StrategyCategory.LOGIT
        elif strategy.startswith('prob'):
            return StrategyCategory.PROB
        else:
            raise ValueError(f"Not supported strategy: {strategy}")

    @staticmethod
    def is_strategy_with_ama_expert(strategy: str) -> bool:
        return StrategyCategory.get_strategy_category(strategy) == StrategyCategory.LOGIT

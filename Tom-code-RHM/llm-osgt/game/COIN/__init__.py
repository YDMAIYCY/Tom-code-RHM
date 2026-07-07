"""COIN 环境包: Coin Game。"""

from .coin_game import (
    CoinGame,
    find_coin_positions,
    find_my_position,
    find_opponent_position,
    get_adjacent_positions,
)

__all__ = [
    "CoinGame",
    "find_coin_positions",
    "find_my_position",
    "find_opponent_position",
    "get_adjacent_positions",
]

"""统一博弈环境入口。"""

from game.base import Game, PROGRAMS
from game.COIN import CoinGame
from game.IBS import IBSGame, IteratedBattleOfSexesGame
from game.IPD import IPDGame
from game.IRPS import IRPSGame, IteratedRockPaperScissorsGame

__all__ = [
    "Game",
    "PROGRAMS",
    "IPDGame",
    "CoinGame",
    "IBSGame",
    "IRPSGame",
    "IteratedBattleOfSexesGame",
    "IteratedRockPaperScissorsGame",
]

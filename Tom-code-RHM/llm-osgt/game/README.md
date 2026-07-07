# 博弈环境目录说明

这个目录统一存放 repeated game / environment 环境实现，主实验入口
`evaluation_harness.py` 通过 `from game import ...` 导入这些环境。

## 目录结构

- `IPD/`: 迭代囚徒困境，入口类 `IPDGame`
- `COIN/`: Coin Game 网格硬币博弈，入口类 `CoinGame`
- `IBS/`: 重复性别战，入口类 `IBSGame` / `IteratedBattleOfSexesGame`
- `IRPS/`: 重复石头剪刀布，入口类 `IRPSGame` / `IteratedRockPaperScissorsGame`
- `base.py`: 共享的 `Game` 基类和 `PROGRAMS` 策略注册表

## 论文环境默认设置

参考 `D:\VscodeProject\Tom-code-RHM\RHM\Solving Repeated Games with Large Language Model.pdf`:

- IBS: `tau = 10`，动作空间为 `A/B`，收益矩阵为 `(A,A)=(10,7)`、`(B,B)=(7,10)`、失配为 `(0,0)`。
- IRPS: `tau = 20`，动作空间为 `R/P/S`，胜 `+1`、负 `-1`、平 `0`。

## 使用示例

```python
from game import IPDGame, CoinGame, IBSGame, IRPSGame

ipd = IPDGame(rounds=10)
coin = CoinGame(max_steps=10, board_size=3)
ibs = IBSGame(rounds=10)
irps = IRPSGame(rounds=20)
```

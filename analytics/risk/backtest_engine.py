import pandas as pd
import numpy as np


class BacktestEngine:
    """
    Motor de backtest simplificado baseado em capital composto.

    Premissas:
        - Risco fixo por trade (% do capital)
        - Execução sequencial
        - Sem sobreposição de posições
        - Sem slippage ou taxa (EDA estrutural)

    Métricas:
        - Capital final
        - Expectancy teórica
        - Max drawdown
        - Sharpe por trade
        - Profit factor
        - Total de trades
    """

    @staticmethod
    def run(
        df: pd.DataFrame,
        rr: float,
        risk_per_trade: float = 0.01
    ) -> dict:

        if df.empty:
            return BacktestEngine._empty_result()

        df = df.copy()
        df = df[df["target"].notna()].reset_index(drop=True)

        if df.empty:
            return BacktestEngine._empty_result()

        capital = 1.0
        equity_curve = []
        trade_returns = []

        for _, row in df.iterrows():

            if row["target"] == 1:
                trade_return = risk_per_trade * rr
            else:
                trade_return = -risk_per_trade

            capital *= (1 + trade_return)

            equity_curve.append(capital)
            trade_returns.append(trade_return)

        equity_series = pd.Series(equity_curve)
        trade_returns = pd.Series(trade_returns)

        # Sharpe por trade (sem anualização artificial)
        sharpe = 0.0
        if trade_returns.std() > 0:
            sharpe = trade_returns.mean() / trade_returns.std()

        max_dd = BacktestEngine._max_drawdown(equity_series)

        win_rate = df["target"].mean()

        expectancy = (win_rate * rr) - ((1 - win_rate) * 1)

        gross_profit = (df["target"] == 1).sum() * rr
        gross_loss = (df["target"] == 0).sum() * 1

        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else np.inf
        )

        return {
            "final_capital": float(capital),
            "expectancy": float(expectancy),
            "max_drawdown": float(max_dd),
            "sharpe_per_trade": float(sharpe),
            "profit_factor": float(profit_factor),
            "total_trades": int(len(df))
        }

    @staticmethod
    def _max_drawdown(equity: pd.Series) -> float:

        rolling_max = equity.cummax()
        drawdown = (equity - rolling_max) / rolling_max
        return float(drawdown.min())

    @staticmethod
    def _empty_result() -> dict:
        return {
            "final_capital": 1.0,
            "expectancy": 0.0,
            "max_drawdown": 0.0,
            "sharpe_per_trade": 0.0,
            "profit_factor": 0.0,
            "total_trades": 0
        }

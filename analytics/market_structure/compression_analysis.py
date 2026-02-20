import pandas as pd
import numpy as np


class ExpectancyAnalysis:
    """
    Módulo central de cálculo de edge estatístico.

    Métricas calculadas:
        - win_rate
        - loss_rate
        - expectancy
        - profit_factor
        - payoff_ratio
        - total_trades

    Utilizado por todos os estudos condicionais.
    """

    @staticmethod
    def calculate(
        df: pd.DataFrame,
        rr: float
    ) -> dict:

        df = df.copy()
        df = df[df["target"].notna()]

        if df.empty:
            return {
                "win_rate": 0.0,
                "loss_rate": 0.0,
                "expectancy": 0.0,
                "profit_factor": 0.0,
                "payoff_ratio": 0.0,
                "total_trades": 0
            }

        total_trades = len(df)

        wins = (df["target"] == 1).sum()
        losses = (df["target"] == 0).sum()

        win_rate = wins / total_trades
        loss_rate = losses / total_trades

        expectancy = (win_rate * rr) - (loss_rate * 1)

        gross_profit = wins * rr
        gross_loss = losses * 1

        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else np.inf
        )

        payoff_ratio = rr  # fixo pois stop = 1

        return {
            "win_rate": float(win_rate),
            "loss_rate": float(loss_rate),
            "expectancy": float(expectancy),
            "profit_factor": float(profit_factor),
            "payoff_ratio": float(payoff_ratio),
            "total_trades": int(total_trades)
        }

import pandas as pd
import numpy as np


class RRStudy:
    """
    Estudo estatístico simplificado de Risk/Reward.

    Contexto no projeto:
        - Utilizado apenas na fase de EDA
        - Avalia viabilidade estrutural do RR escolhido
        - Não substitui o RRLabeling oficial

    Estratégia:
        - Entrada no close
        - Stop = 1 ATR
        - Target = RR * ATR
        - Janela futura fixa (lookahead)
    """

    @staticmethod
    def analyze(
        df: pd.DataFrame,
        rr: float = 2.0,
        atr_window: int = 14,
        lookahead: int = 10
    ) -> dict:

        if df.empty:
            return {"win_rate": 0.0, "total_trades": 0}

        required_cols = {"high", "low", "close"}
        if not required_cols.issubset(df.columns):
            raise ValueError(f"Colunas obrigatórias ausentes: {required_cols}")

        df = df.copy()
        df = df.sort_values("timestamp").reset_index(drop=True)

        # ==========================================================
        # ATR simplificado (True Range real)
        # ==========================================================

        prev_close = df["close"].shift(1)

        tr1 = df["high"] - df["low"]
        tr2 = (df["high"] - prev_close).abs()
        tr3 = (df["low"] - prev_close).abs()

        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        df["atr"] = tr.rolling(atr_window).mean()

        wins = 0
        losses = 0

        total_rows = len(df)

        for i in range(total_rows - lookahead):

            atr_value = df.loc[i, "atr"]

            if pd.isna(atr_value):
                continue

            entry = df.loc[i, "close"]

            stop = entry - atr_value
            target = entry + (atr_value * rr)

            future = df.loc[i + 1:i + lookahead]

            hit_take = (future["high"] >= target).any()
            hit_stop = (future["low"] <= stop).any()

            if hit_take and not hit_stop:
                wins += 1
            elif hit_stop and not hit_take:
                losses += 1

        total = wins + losses

        if total == 0:
            return {"win_rate": 0.0, "total_trades": 0}

        return {
            "win_rate": float(wins / total),
            "total_trades": int(total)
        }

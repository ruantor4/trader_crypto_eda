import pandas as pd
import numpy as np

from analytics.regime.regime_detection import RegimeDetection
from analytics.edge.expectancy_analysis import ExpectancyAnalysis


class BearRRSensitivity:
    """
    Avalia sensibilidade de diferentes RR ratios em regime Bear.

    Processo:
        1) Detecta regime 1D
        2) Propaga regime para 4H
        3) Simula short com ATR
        4) Calcula métricas completas para múltiplos RR

    Métricas retornadas por RR:
        - win_rate
        - loss_rate
        - expectancy
        - profit_factor
        - payoff_ratio
        - total_trades
    """

    @staticmethod
    def generate_labels(
        df: pd.DataFrame,
        rr_ratio: float = 2.0,
        atr_period: int = 14,
        atr_mult: float = 1.5,
        lookahead: int = 50
    ) -> pd.DataFrame:

        df = df.copy().reset_index(drop=True)

        # ==========================================================
        # ATR
        # ==========================================================

        high_low = df["high"] - df["low"]
        high_close = (df["high"] - df["close"].shift()).abs()
        low_close = (df["low"] - df["close"].shift()).abs()

        tr = pd.concat(
            [high_low, high_close, low_close],
            axis=1
        ).max(axis=1)

        df["atr"] = tr.rolling(atr_period).mean()

        targets = []

        for i in range(len(df) - 1):

            entry = df.loc[i, "close"]
            atr = df.loc[i, "atr"]

            if pd.isna(atr):
                targets.append(np.nan)
                continue

            stop = entry + (atr * atr_mult)
            tp = entry - (atr * atr_mult * rr_ratio)

            outcome = np.nan

            for j in range(i + 1, min(i + lookahead, len(df))):

                high = df.loc[j, "high"]
                low = df.loc[j, "low"]

                if low <= tp:
                    outcome = 1
                    break

                if high >= stop:
                    outcome = 0
                    break

            targets.append(outcome)

        targets.append(np.nan)

        df["target"] = targets

        return df

    @staticmethod
    def analyze(
        df_4h: pd.DataFrame,
        df_1d: pd.DataFrame,
        rr_list: list = [1.0, 1.5, 2.0]
    ) -> dict:

        if df_4h.empty or df_1d.empty:
            return {}

        df_4h = df_4h.copy()
        df_1d = df_1d.copy()

        # ==========================================================
        # 1️⃣ Regime oficial
        # ==========================================================

        df_1d = RegimeDetection.label(df_1d)

        df_4h["timestamp"] = pd.to_datetime(df_4h["timestamp"], utc=True)
        df_1d["timestamp"] = pd.to_datetime(df_1d["timestamp"], utc=True)

        df_4h["date"] = df_4h["timestamp"].dt.floor("D")
        df_1d["date"] = df_1d["timestamp"].dt.floor("D")

        df_merged = df_4h.merge(
            df_1d[["date", "regime"]],
            on="date",
            how="left"
        )

        results = {}

        # ==========================================================
        # 2️⃣ Sensibilidade por RR
        # ==========================================================

        for rr in rr_list:

            labeled = BearRRSensitivity.generate_labels(
                df_merged,
                rr_ratio=rr
            )

            subset = labeled[
                (labeled["regime"] == "bear") &
                (labeled["target"].notna())
            ]

            metrics = ExpectancyAnalysis.calculate(
                subset,
                rr=rr
            )

            results[float(rr)] = metrics

        return results

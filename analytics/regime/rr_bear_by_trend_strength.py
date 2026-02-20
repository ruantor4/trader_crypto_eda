import pandas as pd
import numpy as np

from analytics.regime.regime_detection import RegimeDetection
from analytics.edge.expectancy_analysis import ExpectancyAnalysis


class RRBearByTrendStrength:
    """
    Analisa performance do RR em regime Bear condicionado à força da tendência.

    Cenários:
        - bear_only
        - bear_trend_active

    Métricas:
        - win_rate
        - loss_rate
        - expectancy
        - profit_factor
        - payoff_ratio
        - total_trades
    """

    @staticmethod
    def analyze(
        df_4h: pd.DataFrame,
        df_1d: pd.DataFrame,
        rr: float = 1.5
    ) -> dict:

        if df_4h.empty or df_1d.empty:
            return {
                k: ExpectancyAnalysis.calculate(pd.DataFrame(), rr)
                for k in ["bear_only", "bear_trend_active"]
            }

        df_4h = df_4h.copy()
        df_1d = df_1d.copy()

        # ==========================================================
        # 1️⃣ Regime oficial
        # ==========================================================

        df_1d = RegimeDetection.label(df_1d)
        df_1d = df_1d.sort_values("timestamp").reset_index(drop=True)

        # ==========================================================
        # 2️⃣ Estrutura de tendência Bear
        # ==========================================================

        df_1d["ema50"] = df_1d["close"].ewm(
            span=50,
            adjust=False
        ).mean()

        df_1d["ema21"] = df_1d["close"].ewm(
            span=21,
            adjust=False
        ).mean()

        df_1d["bear_trend_active"] = (
            (df_1d["ema21"] < df_1d["ema50"]) &
            (df_1d["close"] < df_1d["ema21"])
        )

        # ==========================================================
        # 3️⃣ Mapear 1D → 4H
        # ==========================================================

        df_4h["timestamp"] = pd.to_datetime(df_4h["timestamp"], utc=True)
        df_1d["timestamp"] = pd.to_datetime(df_1d["timestamp"], utc=True)

        df_4h["date"] = df_4h["timestamp"].dt.floor("D")
        df_1d["date"] = df_1d["timestamp"].dt.floor("D")

        df_merged = df_4h.merge(
            df_1d[
                ["date", "regime", "bear_trend_active"]
            ],
            on="date",
            how="left"
        )

        # ==========================================================
        # 4️⃣ Cenários
        # ==========================================================

        scenarios = {
            "bear_only": df_merged[
                df_merged["regime"] == "bear"
            ],
            "bear_trend_active": df_merged[
                (df_merged["regime"] == "bear") &
                (df_merged["bear_trend_active"])
            ]
        }

        results = {}

        for name, subset in scenarios.items():

            subset = subset[subset["target"].notna()]

            metrics = ExpectancyAnalysis.calculate(
                subset,
                rr=rr
            )

            results[name] = metrics

        return results

import pandas as pd
import numpy as np

from analytics.regime.regime_detection import RegimeDetection
from analytics.edge.expectancy_analysis import ExpectancyAnalysis


class RRByRegime:
    """
    Analisa performance condicionada ao regime macro (1D).

    Métricas calculadas:
        - win_rate
        - loss_rate
        - expectancy
        - profit_factor
        - payoff_ratio
        - total_trades

    Utilizado na fase de EDA para validar edge estrutural.
    """

    @staticmethod
    def analyze(
        df_4h: pd.DataFrame,
        df_1d: pd.DataFrame,
        rr: float = 2.0
    ) -> dict:

        if df_4h.empty or df_1d.empty:
            return {
                "bull": ExpectancyAnalysis.calculate(pd.DataFrame(), rr),
                "bear": ExpectancyAnalysis.calculate(pd.DataFrame(), rr)
            }

        df_4h = df_4h.copy()
        df_1d = df_1d.copy()

        # ==========================================================
        # 1️⃣ Regime detection oficial (1D)
        # ==========================================================

        df_1d = RegimeDetection.label(df_1d)
        df_1d = df_1d[["timestamp", "regime"]]

        # Garantia de datetime UTC
        df_4h["timestamp"] = pd.to_datetime(df_4h["timestamp"], utc=True)
        df_1d["timestamp"] = pd.to_datetime(df_1d["timestamp"], utc=True)

        # ==========================================================
        # 2️⃣ Mapear regime 1D → 4H
        # ==========================================================

        df_4h["date"] = df_4h["timestamp"].dt.floor("D")
        df_1d["date"] = df_1d["timestamp"].dt.floor("D")

        df_merged = df_4h.merge(
            df_1d[["date", "regime"]],
            on="date",
            how="left"
        )

        # ==========================================================
        # 3️⃣ Cálculo de métricas por regime
        # ==========================================================

        results = {}

        for regime in ["bull", "bear"]:

            subset = df_merged[
                (df_merged["regime"] == regime) &
                (df_merged["target"].notna())
            ]

            metrics = ExpectancyAnalysis.calculate(
                subset,
                rr=rr
            )

            results[regime] = metrics

        return results

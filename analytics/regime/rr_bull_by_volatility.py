import pandas as pd
import numpy as np

from analytics.regime.regime_detection import RegimeDetection
from analytics.edge.expectancy_analysis import ExpectancyAnalysis


class RRBullByVolatility:
    """
    Analisa performance em regime Bull condicionado ao nível de volatilidade 1D.

    Métricas calculadas:
        - win_rate
        - loss_rate
        - expectancy
        - profit_factor
        - payoff_ratio
        - total_trades

    Utilizado na fase de EDA para validar edge estrutural por regime de volatilidade.
    """

    @staticmethod
    def analyze(
        df_4h: pd.DataFrame,
        df_1d: pd.DataFrame,
        rr: float = 2.0
    ) -> dict:

        if df_4h.empty or df_1d.empty:
            return {
                k: ExpectancyAnalysis.calculate(pd.DataFrame(), rr)
                for k in ["low", "mid_low", "mid_high", "high"]
            }

        df_4h = df_4h.copy()
        df_1d = df_1d.copy()

        # ==========================================================
        # 1️⃣ Regime detection oficial
        # ==========================================================

        df_1d = RegimeDetection.label(df_1d)
        df_1d = df_1d.sort_values("timestamp").reset_index(drop=True)

        # ==========================================================
        # 2️⃣ Volatilidade 1D (rolling 30)
        # ==========================================================

        df_1d["return"] = df_1d["close"].pct_change()
        df_1d["volatility"] = df_1d["return"].rolling(30).std()

        vol_valid = df_1d["volatility"].dropna()

        if vol_valid.empty:
            return {
                k: ExpectancyAnalysis.calculate(pd.DataFrame(), rr)
                for k in ["low", "mid_low", "mid_high", "high"]
            }

        df_1d.loc[vol_valid.index, "vol_bin"] = pd.qcut(
            vol_valid,
            q=4,
            labels=["low", "mid_low", "mid_high", "high"],
            duplicates="drop"
        )

        # ==========================================================
        # 3️⃣ Mapear regime + vol para 4H
        # ==========================================================

        df_4h["timestamp"] = pd.to_datetime(df_4h["timestamp"], utc=True)
        df_1d["timestamp"] = pd.to_datetime(df_1d["timestamp"], utc=True)

        df_4h["date"] = df_4h["timestamp"].dt.floor("D")
        df_1d["date"] = df_1d["timestamp"].dt.floor("D")

        df_merged = df_4h.merge(
            df_1d[["date", "regime", "vol_bin"]],
            on="date",
            how="left"
        )

        # ==========================================================
        # 4️⃣ Métricas por faixa de volatilidade (Bull apenas)
        # ==========================================================

        results = {}

        for vol_bin in ["low", "mid_low", "mid_high", "high"]:

            subset = df_merged[
                (df_merged["regime"] == "bull") &
                (df_merged["vol_bin"] == vol_bin) &
                (df_merged["target"].notna())
            ]

            metrics = ExpectancyAnalysis.calculate(
                subset,
                rr=rr
            )

            results[vol_bin] = metrics

        return results

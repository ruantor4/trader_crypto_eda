import pandas as pd
import numpy as np


class FeatureEngineering:
    """
    Responsável pela geração de features técnicas para treinamento de modelos.

    Contexto no projeto:
        - Utilizado após DataIntegrityChecker
        - Antes do labeling (ou após, dependendo do pipeline)
        - Alimenta LSTM / XGBoost / Ensemble

    Conjunto atual de features:
        - Bollinger Bands + Squeeze
        - Volume expansion
        - OBV + slope
        - Distância da EMA200
        - ATR + Percentil
    """

    @staticmethod
    def add_features(df: pd.DataFrame) -> pd.DataFrame:

        if df.empty:
            raise ValueError("DataFrame vazio não pode receber features.")

        required_cols = {"close", "high", "low", "volume"}
        if not required_cols.issubset(df.columns):
            raise ValueError(f"Colunas obrigatórias ausentes: {required_cols}")

        df = df.copy()
        df = df.sort_values("timestamp").reset_index(drop=True)

        # ==========================================================
        # Bollinger Bands
        # ==========================================================

        df["bb_mid"] = df["close"].rolling(20).mean()
        df["bb_std"] = df["close"].rolling(20).std()

        df["bb_upper"] = df["bb_mid"] + 2 * df["bb_std"]
        df["bb_lower"] = df["bb_mid"] - 2 * df["bb_std"]

        # Largura normalizada
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"]

        # Percentil de compressão (Squeeze detector)
        df["bb_width_pct"] = (
            df["bb_width"]
            .rolling(200)
            .rank(pct=True)
        )

        # ==========================================================
        # Volume
        # ==========================================================

        df["volume_mean_20"] = df["volume"].rolling(20).mean()

        # Evita divisão por zero
        df["volume_ratio"] = np.where(
            df["volume_mean_20"] > 0,
            df["volume"] / df["volume_mean_20"],
            np.nan
        )

        # ==========================================================
        # OBV (On-Balance Volume)
        # ==========================================================

        price_diff = df["close"].diff()

        direction = np.where(price_diff > 0, 1,
                     np.where(price_diff < 0, -1, 0))

        df["obv"] = (direction * df["volume"]).cumsum()

        # Inclinação curta do OBV (momentum de acumulação)
        df["obv_slope_5"] = df["obv"].diff(5)

        # ==========================================================
        # EMA200 Distance (Filtro Macro Estrutural)
        # ==========================================================

        df["ema200"] = df["close"].ewm(
            span=200,
            adjust=False
        ).mean()

        df["dist_ema200"] = (
            (df["close"] - df["ema200"]) /
            df["ema200"]
        )

        # ==========================================================
        # ATR Percentile (Volatilidade Relativa)
        # ==========================================================

        tr1 = df["high"] - df["low"]
        tr2 = (df["high"] - df["close"].shift()).abs()
        tr3 = (df["low"] - df["close"].shift()).abs()

        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        df["atr"] = tr.rolling(14).mean()

        df["atr_pct"] = (
            df["atr"]
            .rolling(200)
            .rank(pct=True)
        )

        return df

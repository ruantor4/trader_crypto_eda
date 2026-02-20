import pandas as pd
import numpy as np


class VolatilityAnalysis:
    """
    Responsável pela análise de volatilidade histórica.

    Contexto no projeto:
        - Utilizado na etapa de EDA
        - Base para calibrar ATR
        - Base para segmentação por volatilidade (bull/bear)

    Método atual:
        - Desvio padrão móvel de 30 períodos sobre retornos percentuais
    """

    DEFAULT_WINDOW = 30

    @staticmethod
    def analyze(df: pd.DataFrame) -> dict:
        """
        Calcula métricas básicas de volatilidade móvel.

        Args:
            df: DataFrame contendo coluna 'close'

        Returns:
            dict com:
                - avg_volatility
                - max_volatility
                - min_volatility
        """

        if df.empty:
            raise ValueError("DataFrame vazio não pode ser analisado.")

        if "close" not in df.columns:
            raise ValueError("Coluna 'close' obrigatória para análise.")

        df = df.copy()
        df = df.sort_values("timestamp").reset_index(drop=True)

        df["close"] = df["close"].astype("float64")

        # Retorno percentual
        df["return"] = df["close"].pct_change()

        # Volatilidade rolling
        df["rolling_vol_30"] = (
            df["return"]
            .rolling(VolatilityAnalysis.DEFAULT_WINDOW)
            .std()
        )

        vol = df["rolling_vol_30"].dropna()

        if vol.empty:
            raise ValueError("Dados insuficientes para cálculo de volatilidade.")

        return {
            "avg_volatility": float(vol.mean()),
            "max_volatility": float(vol.max()),
            "min_volatility": float(vol.min())
        }

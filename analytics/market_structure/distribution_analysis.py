import pandas as pd
import numpy as np


class DistributionAnalysis:
    """
    Responsável pela análise estatística da distribuição de retornos.

    Contexto no projeto:
        - Utilizado na etapa de EDA
        - Base para entender assimetria e cauda (fat tails)
        - Ajuda a calibrar risco e modelo

    Métricas calculadas:
        - Média
        - Desvio padrão
        - Skewness (assimetria)
        - Kurtosis (cauda pesada)
        - Máximo e mínimo retorno
    """

    @staticmethod
    def analyze(df: pd.DataFrame) -> dict:
        """
        Calcula estatísticas básicas da distribuição de retornos percentuais.

        Args:
            df: DataFrame contendo coluna 'close'

        Returns:
            dict com métricas estatísticas
        """

        if df.empty:
            raise ValueError("DataFrame vazio não pode ser analisado.")

        if "close" not in df.columns:
            raise ValueError("Coluna 'close' obrigatória para análise.")

        df = df.copy()
        df = df.sort_values("timestamp").reset_index(drop=True)

        df["close"] = df["close"].astype("float64")

        # Retorno percentual simples
        df["return"] = df["close"].pct_change()

        returns = df["return"].dropna()

        if returns.empty:
            raise ValueError("Não há dados suficientes para cálculo de retorno.")

        result = {
            "mean_return": float(returns.mean()),
            "std_return": float(returns.std()),
            "skewness": float(returns.skew()),
            "kurtosis": float(returns.kurt()),
            "max_return": float(returns.max()),
            "min_return": float(returns.min())
        }

        return result

import pandas as pd
import numpy as np


class AnnualStatistics:
    """
    Responsável pelo cálculo de métricas anuais agregadas.

    Contexto no projeto:
        - Utilizado na fase de EDA
        - Ajuda a identificar ciclos
        - Base para validação de regime estrutural

    Métricas calculadas:
        - Retorno anual composto
        - Volatilidade anualizada
        - Máximo drawdown anual
    """

    @staticmethod
    def compute(df: pd.DataFrame) -> pd.DataFrame:

        if df.empty:
            raise ValueError("DataFrame vazio não pode ser processado.")

        required_cols = {"timestamp", "close"}
        if not required_cols.issubset(df.columns):
            raise ValueError(f"Colunas obrigatórias ausentes: {required_cols}")

        df = df.copy()
        df = df.sort_values("timestamp").reset_index(drop=True)

        # Garantia de datetime
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

        # Retorno percentual
        df["return"] = df["close"].pct_change()

        # Remove primeiro NaN
        df = df.dropna(subset=["return"])

        df["year"] = df["timestamp"].dt.year

        def annual_return(x):
            return (1 + x).prod() - 1

        def annual_volatility(x):
            return x.std() * np.sqrt(365)

        def annual_max_drawdown(x):
            return ((x / x.cummax()) - 1).min()

        stats = df.groupby("year").agg(
            annual_return=("return", annual_return),
            volatility=("return", annual_volatility),
            max_drawdown=("close", annual_max_drawdown)
        )

        return stats

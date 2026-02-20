from typing import Dict, Any
import pandas as pd
import numpy as np


class VolatilityBucketAnalysis:
    """
    Classifica períodos em buckets de volatilidade
    e calcula estatísticas estruturais por bucket.

    Métricas:
    - frequency
    - average_volatility
    - average_return
    - total_occurrences
    """

    def __init__(
        self,
        df: pd.DataFrame,
        price_column: str = "close",
        window: int = 20,
    ):
        """
        Inicializa o analisador.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame contendo coluna de preço.
        price_column : str
            Nome da coluna de preço.
        window : int
            Janela para cálculo da volatilidade rolling.
        """

        if price_column not in df.columns:
            raise ValueError(f"DataFrame deve conter a coluna '{price_column}'.")

        self.df = df.copy()
        self.price_column = price_column
        self.window = window

        self.df["return"] = self.df[self.price_column].pct_change()
        self.df["volatility"] = (
            self.df["return"]
            .rolling(window=self.window)
            .std()
        )

    def _assign_buckets(self) -> pd.DataFrame:
        """
        Classifica volatilidade em quartis.

        Returns
        -------
        pd.DataFrame
            DataFrame com coluna 'vol_bucket'.
        """

        df = self.df.dropna(subset=["volatility"]).copy()

        df["vol_bucket"] = pd.qcut(
            df["volatility"],
            q=4,
            labels=["low", "mid_low", "mid_high", "high"]
        )

        return df

    def _build_stats(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Constrói estatísticas por bucket.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame com buckets atribuídos.

        Returns
        -------
        dict
            Estatísticas por bucket.
        """

        results = {}

        total_periods = len(df)

        for bucket in df["vol_bucket"].unique():
            bucket_df = df[df["vol_bucket"] == bucket]

            results[str(bucket)] = {
                "frequency": float(len(bucket_df) / total_periods),
                "average_volatility": float(bucket_df["volatility"].mean()),
                "average_return": float(bucket_df["return"].mean()),
                "total_occurrences": int(len(bucket_df)),
            }

        return results

    def run(self) -> Dict[str, Any]:
        """
        Executa análise de buckets de volatilidade.

        Returns
        -------
        dict
            Estatísticas estruturais por bucket.
        """

        bucket_df = self._assign_buckets()
        results = self._build_stats(bucket_df)

        return results

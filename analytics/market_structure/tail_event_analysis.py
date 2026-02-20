from typing import Dict, Any
import pandas as pd
import numpy as np


class TailEventAnalysis:
    """
    Analisa frequência e intensidade de eventos extremos
    (cauda da distribuição de retornos).

    Métricas:
    - frequency
    - average_return
    - max_return
    - total_occurrences
    """

    def __init__(self, df: pd.DataFrame, price_column: str = "close"):
        """
        Inicializa o analisador.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame contendo coluna de preço.
        price_column : str
            Nome da coluna de preço.
        """

        if price_column not in df.columns:
            raise ValueError(f"DataFrame deve conter a coluna '{price_column}'.")

        self.df = df.copy()
        self.price_column = price_column

        self.df["return"] = self.df[self.price_column].pct_change()

    def _analyze_threshold(self, threshold: float) -> Dict[str, Any]:
        """
        Calcula estatísticas para um determinado limiar percentual.

        Parameters
        ----------
        threshold : float
            Percentual alvo (ex: 0.05 para +5%).

        Returns
        -------
        dict
            Estatísticas do evento extremo.
        """

        if threshold > 0:
            events = self.df[self.df["return"] >= threshold]["return"]
        else:
            events = self.df[self.df["return"] <= threshold]["return"]

        total_events = len(events)
        total_periods = len(self.df)

        if total_events == 0:
            return {
                "frequency": 0.0,
                "average_return": None,
                "max_return": None,
                "total_occurrences": 0,
            }

        return {
            "frequency": float(total_events / total_periods),
            "average_return": float(events.mean()),
            "max_return": float(events.max() if threshold > 0 else events.min()),
            "total_occurrences": int(total_events),
        }

    def run(self) -> Dict[str, Any]:
        """
        Executa análise de eventos extremos para múltiplos níveis.

        Returns
        -------
        dict
            Estatísticas por nível de evento extremo.
        """

        thresholds = [0.03, 0.05, 0.10, -0.03, -0.05, -0.10]

        results = {}

        for threshold in thresholds:
            key = f"{int(threshold * 100)}pct"
            results[key] = self._analyze_threshold(threshold)

        return results

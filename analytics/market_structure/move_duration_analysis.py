from typing import Dict, Any
import pandas as pd
import numpy as np


class MoveDurationAnalysis:
    """
    Calcula o tempo necessário para o preço atingir determinados
    níveis percentuais de movimento (positivo e negativo).

    Métricas:
    - average_time_to_target
    - median_time_to_target
    - max_time_to_target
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

    def _calculate_time_to_target(self, target_pct: float) -> list:
        """
        Calcula tempo (em candles) até atingir o alvo percentual.

        Parameters
        ----------
        target_pct : float
            Percentual alvo (ex: 0.05 para 5%).

        Returns
        -------
        list
            Lista contendo número de candles até atingir alvo.
        """

        prices = self.df[self.price_column].values
        n = len(prices)

        durations = []

        for i in range(n - 1):
            start_price = prices[i]
            target_price = start_price * (1 + target_pct)

            for j in range(i + 1, n):
                if (target_pct > 0 and prices[j] >= target_price) or (
                    target_pct < 0 and prices[j] <= target_price
                ):
                    durations.append(j - i)
                    break

        return durations

    def _build_stats(self, durations: list) -> Dict[str, Any]:
        """
        Constrói estatísticas básicas de duração.

        Parameters
        ----------
        durations : list
            Lista de durações.

        Returns
        -------
        dict
            Estatísticas resumidas.
        """

        if len(durations) == 0:
            return {
                "average_time": None,
                "median_time": None,
                "max_time": None,
                "total_occurrences": 0,
            }

        return {
            "average_time": float(np.mean(durations)),
            "median_time": float(np.median(durations)),
            "max_time": int(np.max(durations)),
            "total_occurrences": int(len(durations)),
        }

    def run(self) -> Dict[str, Any]:
        """
        Executa análise de duração para múltiplos níveis percentuais.

        Returns
        -------
        dict
            Estatísticas por nível de movimento.
        """

        targets = [0.05, 0.10, -0.05, -0.10]

        results = {}

        for target in targets:
            durations = self._calculate_time_to_target(target)
            results[f"{int(target * 100)}pct"] = self._build_stats(durations)

        return results

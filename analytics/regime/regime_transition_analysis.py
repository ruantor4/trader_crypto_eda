from typing import Dict, Any
import pandas as pd


class RegimeTransitionAnalysis:
    """
    Calcula matriz de transição entre regimes consecutivos.

    Métricas:
    - transition_counts
    - transition_probabilities
    - regime_persistence
    """

    def __init__(self, df: pd.DataFrame):
        """
        Inicializa o analisador.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame contendo coluna 'regime'.
        """

        if "regime" not in df.columns:
            raise ValueError("DataFrame deve conter a coluna 'regime'.")

        self.df = df.copy()

    def _calculate_transitions(self) -> pd.DataFrame:
        """
        Gera pares consecutivos de regime atual e próximo.

        Returns
        -------
        pd.DataFrame
            DataFrame com colunas:
            - current_regime
            - next_regime
        """

        df = self.df.copy()
        df["next_regime"] = df["regime"].shift(-1)

        transitions = df.dropna(subset=["next_regime"])[
            ["regime", "next_regime"]
        ].rename(columns={"regime": "current_regime"})

        return transitions

    def run(self) -> Dict[str, Any]:
        """
        Executa análise de transição entre regimes.

        Returns
        -------
        dict
            Estatísticas de transição.
        """

        transitions = self._calculate_transitions()

        counts = pd.crosstab(
            transitions["current_regime"],
            transitions["next_regime"]
        )

        probabilities = counts.div(counts.sum(axis=1), axis=0)

        persistence = {}

        for regime in probabilities.index:
            if regime in probabilities.columns:
                persistence[regime] = float(probabilities.loc[regime, regime])
            else:
                persistence[regime] = 0.0

        return {
            "transition_counts": counts.to_dict(),
            "transition_probabilities": probabilities.to_dict(),
            "regime_persistence": persistence,
        }

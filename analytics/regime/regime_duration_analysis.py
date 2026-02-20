from typing import Dict, Any
import pandas as pd


class RegimeDurationAnalysis:
    """
    Calcula estatísticas de duração dos regimes (bull, bear, sideways).

    Métricas:
    - average_duration
    - max_duration
    - min_duration
    - total_cycles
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

    def _calculate_regime_blocks(self) -> pd.DataFrame:
        """
        Identifica blocos consecutivos de regime.

        Returns
        -------
        pd.DataFrame
            DataFrame com regime e duração de cada bloco.
        """

        df = self.df.copy()

        df["regime_change"] = df["regime"] != df["regime"].shift(1)
        df["regime_block"] = df["regime_change"].cumsum()

        blocks = (
            df.groupby("regime_block")
            .agg(
                regime=("regime", "first"),
                duration=("regime", "count"),
            )
            .reset_index(drop=True)
        )

        return blocks

    def run(self) -> Dict[str, Any]:
        """
        Executa a análise de duração dos regimes.

        Returns
        -------
        dict
            Estatísticas de duração por regime.
        """

        blocks = self._calculate_regime_blocks()

        results = {}

        for regime in blocks["regime"].unique():
            regime_blocks = blocks[blocks["regime"] == regime]
            durations = regime_blocks["duration"]

            results[regime] = {
                "average_duration": float(durations.mean()),
                "max_duration": int(durations.max()),
                "min_duration": int(durations.min()),
                "total_cycles": int(len(durations)),
            }

        all_durations = blocks["duration"]

        results["overall"] = {
            "average_duration": float(all_durations.mean()),
            "max_duration": int(all_durations.max()),
            "min_duration": int(all_durations.min()),
            "total_cycles": int(len(all_durations)),
        }

        return results

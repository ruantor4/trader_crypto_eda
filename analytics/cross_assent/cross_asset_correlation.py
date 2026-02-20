from typing import Dict, Any
import pandas as pd
import numpy as np


class CrossAssetCorrelation:
    """
    Calcula correlação entre múltiplos ativos
    com base nos retornos percentuais.

    Métricas:
    - correlation_matrix
    - rolling_correlation (opcional)
    """

    def __init__(
        self,
        data: Dict[str, pd.DataFrame],
        price_column: str = "close"
    ):
        """
        Inicializa análise de correlação cross-asset.

        Parameters
        ----------
        data : Dict[str, pd.DataFrame]
            Dicionário no formato:
            {
                "BTC": df_btc,
                "ETH": df_eth,
                ...
            }
        price_column : str
            Nome da coluna de preço.
        """

        if not isinstance(data, dict):
            raise ValueError("data deve ser um dicionário {symbol: DataFrame}")

        self.data = data
        self.price_column = price_column

        self.returns = self._prepare_returns()

    def _prepare_returns(self) -> pd.DataFrame:
        """
        Constrói DataFrame unificado de retornos alinhados por timestamp.

        Returns
        -------
        pd.DataFrame
            Retornos percentuais alinhados por timestamp.
        """

        returns_dict = {}

        for symbol, df in self.data.items():

            if self.price_column not in df.columns:
                raise ValueError(
                    f"DataFrame de {symbol} não contém '{self.price_column}'"
                )

            temp = df.copy()
            temp["timestamp"] = pd.to_datetime(temp["timestamp"], utc=True)
            temp = temp.sort_values("timestamp")

            temp["return"] = temp[self.price_column].pct_change()

            returns_dict[symbol] = temp.set_index("timestamp")["return"]

        returns_df = pd.concat(returns_dict, axis=1)
        returns_df = returns_df.dropna()

        return returns_df

    def correlation_matrix(self) -> Dict[str, Any]:
        """
        Calcula matriz de correlação estática.

        Returns
        -------
        dict
            Matriz de correlação convertida para dict.
        """

        corr = self.returns.corr()

        return corr.to_dict()

    def rolling_correlation(
        self,
        window: int = 90
    ) -> Dict[str, Any]:
        """
        Calcula correlação rolling média entre todos pares.

        Parameters
        ----------
        window : int
            Janela rolling.

        Returns
        -------
        dict
            Correlação média rolling por par.
        """

        rolling_corr = self.returns.rolling(window).corr()

        results = {}

        symbols = self.returns.columns

        for i in range(len(symbols)):
            for j in range(i + 1, len(symbols)):

                sym1 = symbols[i]
                sym2 = symbols[j]

                pair_series = rolling_corr.loc[
                    (slice(None), sym1),
                    sym2
                ]

                pair_series = pair_series.dropna()

                if pair_series.empty:
                    avg_corr = None
                else:
                    avg_corr = float(pair_series.mean())

                results[f"{sym1}_{sym2}"] = {
                    "average_rolling_correlation": avg_corr
                }

        return results

    def run(self) -> Dict[str, Any]:
        """
        Executa análise completa de correlação cross-asset.

        Returns
        -------
        dict
            Resultado consolidado.
        """

        return {
            "static_correlation": self.correlation_matrix(),
            "rolling_correlation_90": self.rolling_correlation(window=90)
        }

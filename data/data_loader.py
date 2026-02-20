import pandas as pd


class DataLoader:
    """
    Responsável pelo carregamento padronizado de datasets OHLCV.

    Contexto no projeto:
        - Utilizado na etapa EDA
        - Utilizado no labeling
        - Utilizado no backtest
        - Não realiza transformações estatísticas

    Responsabilidade:
        - Carregar CSV
        - Padronizar timestamp
        - Garantir ordenação temporal
        - Garantir tipos numéricos consistentes
    """

    REQUIRED_COLUMNS = [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume"
    ]

    @staticmethod
    def load_csv(path: str) -> pd.DataFrame:
        """
        Carrega dataset OHLCV e aplica padronizações básicas.

        Args:
            path: Caminho do arquivo CSV

        Returns:
            DataFrame ordenado por timestamp
        """

        df = pd.read_csv(path)

        # Validação mínima estrutural
        missing_cols = set(DataLoader.REQUIRED_COLUMNS) - set(df.columns)
        if missing_cols:
            raise ValueError(
                f"Colunas obrigatórias ausentes no dataset: {missing_cols}"
            )

        # Padronização de timestamp
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

        # Garantia de tipagem numérica
        numeric_cols = ["open", "high", "low", "close", "volume"]
        df[numeric_cols] = df[numeric_cols].astype("float64")

        # Ordenação temporal
        df = df.sort_values("timestamp").reset_index(drop=True)

        return df

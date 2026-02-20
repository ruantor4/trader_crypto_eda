import pandas as pd


class RegimeDetection:
    """
    Responsável pela classificação estrutural de regime de mercado.

    Contexto no projeto:
        - Utilizado na camada macro (1D)
        - Serve como filtro pré-IA
        - Base inicial: relação preço vs EMA200

    Regimes:
        - bull     → preço acima da EMA200
        - bear     → preço abaixo da EMA200
        - sideways → fallback estrutural (caso de igualdade)

    Não executa:
        - Indicadores adicionais
        - Filtros macro avançados
        - Decisão de trade
    """

    @staticmethod
    def detect(df: pd.DataFrame) -> dict:
        """
        Classifica regime e retorna proporção percentual de tempo em cada regime.

        Args:
            df: DataFrame 1D contendo coluna 'close'

        Returns:
            dict:
                {
                    "bull": float,
                    "bear": float,
                    "sideways": float
                }
        """

        if df.empty:
            raise ValueError("DataFrame vazio não pode ser processado.")

        df = df.copy()

        df = df.sort_values("timestamp").reset_index(drop=True)

        if "close" not in df.columns:
            raise ValueError("Coluna 'close' obrigatória para regime.")

        df["close"] = df["close"].astype("float64")

        # EMA200 estrutural
        df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()

        # Inicializa como sideways
        df["regime"] = "sideways"

        df.loc[df["close"] > df["ema200"], "regime"] = "bull"
        df.loc[df["close"] < df["ema200"], "regime"] = "bear"

        counts = df["regime"].value_counts(normalize=True)

        return counts.to_dict()

    @staticmethod
    def label(df: pd.DataFrame) -> pd.DataFrame:
        """
        Retorna DataFrame com coluna 'regime'.

        Utilizado quando precisamos mesclar regime com timeframe 4H.

        Args:
            df: DataFrame 1D

        Returns:
            DataFrame com coluna adicional 'regime'
        """

        if df.empty:
            raise ValueError("DataFrame vazio não pode ser processado.")

        df = df.copy()
        df = df.sort_values("timestamp").reset_index(drop=True)

        df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()

        df["regime"] = "sideways"
        df.loc[df["close"] > df["ema200"], "regime"] = "bull"
        df.loc[df["close"] < df["ema200"], "regime"] = "bear"

        return df

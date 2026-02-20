import pandas as pd


class DataIntegrityChecker:
    """
    Responsável por auditoria estrutural de datasets OHLCV.

    Contexto no projeto:
        - Utilizado na fase de EDA
        - Utilizado antes do labeling
        - Não altera lógica de mercado
        - Não executa cálculos estatísticos

    Responsabilidade:
        - Detectar duplicatas
        - Detectar gaps temporais
        - Reindexar dataset (opcional)
    """

    SUPPORTED_TIMEFRAMES = {
        "1d": "1D",
        "4h": "4h",
        "1h": "1h"
    }

    @staticmethod
    def check(
        df: pd.DataFrame,
        timeframe: str,
        return_missing: bool = False
    ) -> dict:
        """
        Realiza auditoria estrutural do dataset.

        Args:
            df: DataFrame contendo coluna 'timestamp'
            timeframe: '1d', '4h' ou '1h'
            return_missing: Se True, retorna lista de timestamps ausentes

        Returns:
            Dicionário com métricas de integridade
        """

        if df.empty:
            raise ValueError("DataFrame vazio não pode ser auditado.")

        df = df.sort_values("timestamp").reset_index(drop=True)

        # Normalização
        timeframe = timeframe.lower()

        if timeframe not in DataIntegrityChecker.SUPPORTED_TIMEFRAMES:
            raise ValueError(f"Timeframe não suportado: {timeframe}")

        # Garantia explícita de datetime
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

        result = {}

        # 1️⃣ Duplicatas
        result["duplicates"] = df.duplicated(subset="timestamp").sum()

        # 2️⃣ Gaps temporais
        expected_range = pd.date_range(
            start=df["timestamp"].iloc[0],
            end=df["timestamp"].iloc[-1],
            freq=DataIntegrityChecker.SUPPORTED_TIMEFRAMES[timeframe]
        )

        missing = expected_range.difference(df["timestamp"])

        result["missing_candles"] = len(missing)
        result["first_timestamp"] = df["timestamp"].iloc[0]
        result["last_timestamp"] = df["timestamp"].iloc[-1]
        result["total_candles"] = len(df)

        if return_missing:
            result["missing_timestamps"] = list(missing)

        return result

    @staticmethod
    def flag_gaps(
        df: pd.DataFrame,
        timeframe: str
    ) -> pd.DataFrame:
        """
        Reindexa o dataset criando coluna 'gap_flag'.

        - Não remove dados originais
        - Não altera estrutura OHLCV
        - Apenas sinaliza candles ausentes

        Returns:
            DataFrame com coluna adicional 'gap_flag'
        """

        if df.empty:
            raise ValueError("DataFrame vazio não pode ser reindexado.")

        df = df.sort_values("timestamp").copy()

        timeframe = timeframe.lower()

        if timeframe not in DataIntegrityChecker.SUPPORTED_TIMEFRAMES:
            raise ValueError(f"Timeframe não suportado: {timeframe}")

        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

        expected_range = pd.date_range(
            start=df["timestamp"].iloc[0],
            end=df["timestamp"].iloc[-1],
            freq=DataIntegrityChecker.SUPPORTED_TIMEFRAMES[timeframe]
        )

        df = df.set_index("timestamp")
        df = df.reindex(expected_range)

        # Flag de gap
        df["gap_flag"] = df["close"].isna()

        df = df.reset_index().rename(columns={"index": "timestamp"})

        return df

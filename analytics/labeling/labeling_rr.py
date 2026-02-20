import pandas as pd
import numpy as np


class RRLabeling:
    """
    Responsável pela geração de labels baseadas em Risk/Reward.

    Estratégia:
        - Entrada no fechamento do candle base
        - Stop baseado em ATR
        - Take baseado em múltiplo de RR
        - Janela futura limitada por lookahead

    Regras:
        target = 1 → Take atingido antes do Stop
        target = 0 → Stop atingido antes do Take
        target = NaN → Nenhum atingido dentro da janela
    """

    @staticmethod
    def generate(
        df: pd.DataFrame,
        rr: float,
        atr_window: int = 14,
        atr_multiplier: float = 1.0,
        lookahead: int = 20
    ) -> pd.DataFrame:

        if df.empty:
            raise ValueError("DataFrame vazio não pode ser rotulado.")

        required_cols = {"timestamp", "open", "high", "low", "close"}
        if not required_cols.issubset(df.columns):
            raise ValueError(f"Colunas obrigatórias ausentes: {required_cols}")

        df = df.copy()
        df = df.sort_values("timestamp").reset_index(drop=True)

        # ==========================================================
        # ATR
        # ==========================================================

        df["prev_close"] = df["close"].shift(1)

        tr1 = df["high"] - df["low"]
        tr2 = (df["high"] - df["prev_close"]).abs()
        tr3 = (df["low"] - df["prev_close"]).abs()

        df["true_range"] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        df["atr"] = df["true_range"].rolling(atr_window).mean()

        # ==========================================================
        # Inicialização
        # ==========================================================

        df["target"] = np.nan

        # ==========================================================
        # Loop principal
        # ==========================================================

        total_rows = len(df)

        for i in range(total_rows - lookahead):

            atr_value = df.loc[i, "atr"]

            # ATR inválido
            if pd.isna(atr_value):
                continue

            # Proteção contra gaps
            if "gap_flag" in df.columns:

                # Se candle base for gap → ignora
                if df.loc[i, "gap_flag"]:
                    continue

                # Se houver gap na janela futura → ignora
                if df.loc[i:i + lookahead, "gap_flag"].any():
                    continue

            entry_price = df.loc[i, "close"]

            stop_distance = atr_value * atr_multiplier

            stop_price = entry_price - stop_distance
            take_price = entry_price + (stop_distance * rr)

            future_window = df.loc[i + 1:i + lookahead]

            hit_stop = False
            hit_take = False

            for _, row in future_window.iterrows():

                if row["low"] <= stop_price:
                    hit_stop = True
                    break

                if row["high"] >= take_price:
                    hit_take = True
                    break

            if hit_take and not hit_stop:
                df.loc[i, "target"] = 1

            elif hit_stop and not hit_take:
                df.loc[i, "target"] = 0

            # Se nenhum foi atingido → permanece NaN

        # ==========================================================
        # Limpeza interna
        # ==========================================================

        df.drop(
            columns=["prev_close", "true_range"],
            inplace=True,
            errors="ignore"
        )

        return df

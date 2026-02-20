import os
import time
import requests
import pandas as pd


class BinanceDownloader:
    """
    Downloader profissional com paginação retroativa.
    Baixa histórico completo disponível na Binance.
    """

    BASE_URL = "https://api.binance.com/api/v3/klines"
    LIMIT = 1000

    INTERVAL_MAP = {
        "1d": "1d",
        "4h": "4h"
    }

    def fetch_full_history(self, symbol: str, timeframe: str) -> pd.DataFrame:

        interval = self.INTERVAL_MAP[timeframe]
        symbol_clean = symbol.replace("/", "")

        print(f"\nBaixando histórico COMPLETO: {symbol} - {timeframe}")

        all_data = []
        end_time = None

        while True:

            params = {
                "symbol": symbol_clean,
                "interval": interval,
                "limit": self.LIMIT
            }

            if end_time:
                params["endTime"] = end_time

            response = requests.get(self.BASE_URL, params=params)

            if response.status_code != 200:
                raise Exception(f"Erro Binance API: {response.text}")

            data = response.json()

            if not data:
                break

            all_data = data + all_data  # prepend

            first_open_time = data[0][0]
            end_time = first_open_time - 1

            print(f"→ +{len(data)} candles")

            time.sleep(0.2)

            if len(data) < self.LIMIT:
                break

        df = self._to_dataframe(all_data)

        print(f"Total candles baixados: {len(df)}")

        return df

    def _to_dataframe(self, raw_data):

        columns = [
            "timestamp", "open", "high", "low", "close", "volume",
            "close_time", "quote_asset_volume", "num_trades",
            "taker_buy_base", "taker_buy_quote", "ignore"
        ]

        df = pd.DataFrame(raw_data, columns=columns)

        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)

        numeric_cols = ["open", "high", "low", "close", "volume"]

        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col])

        df = df[["timestamp", "open", "high", "low", "close", "volume"]]

        df = df.sort_values("timestamp").reset_index(drop=True)

        df = df.drop_duplicates(subset="timestamp")

        return df

    def save(self, df: pd.DataFrame, symbol: str, timeframe: str):

        os.makedirs("datasets", exist_ok=True)

        filename = f"{symbol.replace('/', '')}_{timeframe}.csv"
        path = os.path.join("datasets", filename)

        df.to_csv(path, index=False)

        print(f"Salvo em {path}")

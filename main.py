import os

from config.settings import SYMBOLS, TIMEFRAMES, DATA_DIRECTORY
from utils.logger import LoggerFactory

from data.data_loader import DataLoader
from data.binance_downloader import BinanceDownloader

from analytics.core.data_integrity import DataIntegrityChecker
from analytics.market_structure.annual_statistics import AnnualStatistics
from analytics.market_structure.distribution_analysis import DistributionAnalysis
from analytics.market_structure.volatility_analysis import VolatilityAnalysis
from analytics.regime.regime_detection import RegimeDetection

from analytics.feature.feature_engineering import FeatureEngineering
from analytics.feature.feature_validator import FeatureValidator

from analytics.labeling.labeling_rr import RRLabeling

from analytics.regime.rr_by_regime import RRByRegime
from analytics.regime.rr_trend_by_year import RRTrendByYear
from analytics.regime.bear_rr_sensitivity import BearRRSensitivity
from analytics.regime.bear_rr_by_year import BearRRByYear
from analytics.regime.regime_duration_analysis import RegimeDurationAnalysis
from analytics.regime.regime_transition_analysis import RegimeTransitionAnalysis

from analytics.market_structure.tail_event_analysis import TailEventAnalysis
from analytics.market_structure.move_duration_analysis import MoveDurationAnalysis
from analytics.market_structure.volatility_bucket_analysis import VolatilityBucketAnalysis

from analytics.edge.edge_report import EdgeReport

from analytics.risk.backtest_engine import BacktestEngine


logger = LoggerFactory.create_logger("EDA_MAIN")


# ==========================================================
# 0️⃣ GARANTIR DADOS
# ==========================================================

def ensure_data_exists():

    logger.info("===== VERIFICAÇÃO DE DADOS =====")

    if not os.path.exists(DATA_DIRECTORY):
        os.makedirs(DATA_DIRECTORY)

    downloader = BinanceDownloader()

    for symbol in SYMBOLS:
        for tf in TIMEFRAMES.values():

            filename = f"{symbol.replace('/', '')}_{tf}.csv"
            path = os.path.join(DATA_DIRECTORY, filename)

            if not os.path.exists(path):

                logger.warning(f"Arquivo ausente: {filename} → baixando...")

                df = downloader.fetch_full_history(symbol, tf)
                downloader.save(df, symbol, tf)

                logger.info(f"Download concluído: {filename}")

            else:
                logger.info(f"Arquivo encontrado: {filename}")


# ==========================================================
# 1️⃣ AUDITORIA
# ==========================================================

def audit_all():

    logger.info("===== AUDITORIA DE DADOS =====")

    for symbol in SYMBOLS:
        for tf in TIMEFRAMES.values():

            filename = f"{symbol.replace('/', '')}_{tf}.csv"
            path = os.path.join(DATA_DIRECTORY, filename)

            if not os.path.exists(path):
                logger.error(f"Arquivo inexistente: {filename}")
                continue

            df = DataLoader.load_csv(path)

            result = DataIntegrityChecker.check(
                df,
                tf,
                return_missing=True
            )

            logger.info(f"{symbol} - {tf}")
            logger.info(result)


# ==========================================================
# 2️⃣ EDA COMPLETO POR MOEDA
# ==========================================================

def run_eda_for_symbol(symbol: str):

    logger.info(f"===== EDA {symbol} =====")

    path_execution = os.path.join(
        DATA_DIRECTORY,
        f"{symbol.replace('/', '')}_{TIMEFRAMES['execution']}.csv"
    )

    path_macro = os.path.join(
        DATA_DIRECTORY,
        f"{symbol.replace('/', '')}_{TIMEFRAMES['macro']}.csv"
    )

    df_execution = DataLoader.load_csv(path_execution)
    df_macro = DataLoader.load_csv(path_macro)

    df_execution = DataIntegrityChecker.flag_gaps(
        df_execution,
        TIMEFRAMES["execution"]
    )

    # ======================================================
    # EDA SUMMARY INSTITUCIONAL
    # ======================================================


    # ======================================================
    # REGIME ANALYSIS
    # ======================================================

    regime_duration = RegimeDurationAnalysis.analyze(df_macro)
    regime_transition = RegimeTransitionAnalysis.analyze(df_macro)

    logger.info(f"Regime Duration: {regime_duration}")
    logger.info(f"Regime Transition: {regime_transition}")

    # ======================================================
    # MARKET STRUCTURE
    # ======================================================

    tail_events = TailEventAnalysis.analyze(df_macro)
    move_duration = MoveDurationAnalysis.analyze(df_macro)
    vol_buckets = VolatilityBucketAnalysis.analyze(df_macro)

    logger.info(f"Tail Events: {tail_events}")
    logger.info(f"Move Duration: {move_duration}")
    logger.info(f"Volatility Buckets: {vol_buckets}")

    # ======================================================
    # FEATURE ENGINEERING
    # ======================================================

    df_execution = FeatureEngineering.add_features(df_execution)

    # ======================================================
    # LABELING
    # ======================================================

    df_labeled = RRLabeling.generate(df_execution, rr=2.0)

    total_trades = df_labeled["target"].notna().sum()
    win_rate = df_labeled["target"].mean()

    logger.info(f"Trades: {total_trades}")
    logger.info(f"Win Rate: {win_rate}")

    # ======================================================
    # EDGE STUDIES
    # ======================================================

    rr_by_regime = RRByRegime.analyze(df_labeled, df_macro)
    rr_by_year = RRTrendByYear.analyze(df_labeled, df_macro)
    bear_sensitivity = BearRRSensitivity.analyze(df_labeled, df_macro)
    bear_yearly = BearRRByYear.analyze(df_labeled, df_macro)

    logger.info(f"RR by Regime: {rr_by_regime}")
    logger.info(f"RR by Year: {rr_by_year}")
    logger.info(f"Bear Sensitivity: {bear_sensitivity}")
    logger.info(f"Bear Yearly: {bear_yearly}")

    # ======================================================
    # FEATURE VALIDATION
    # ======================================================

    features = [
        "bb_width_pct",
        "volume_ratio",
        "obv_slope_5",
        "dist_ema200",
        "atr_pct"
    ]

    feature_validation = FeatureValidator.validate(
        df_labeled,
        features
    )

    logger.info(f"Feature Validation: {feature_validation}")

    # ======================================================
    # EDGE REPORT
    # ======================================================

    edge = EdgeReport.generate(df_labeled, df_macro)
    logger.info(f"EDGE REPORT: {edge}")

    # ======================================================
    # BACKTEST EXPLORATÓRIO (EDA)
    # ======================================================

    backtest = BacktestEngine.run(df_labeled, rr=2.0)
    logger.info(f"Backtest: {backtest}")

    logger.info(f"===== FIM {symbol} =====")


# ==========================================================
# MAIN
# ==========================================================

def main():

    logger.info("===== INÍCIO EDA SISTEMA =====")

    ensure_data_exists()
    audit_all()

    for symbol in SYMBOLS:
        run_eda_for_symbol(symbol)

    logger.info("===== FIM EDA SISTEMA =====")


if __name__ == "__main__":
    main()

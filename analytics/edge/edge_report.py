from typing import Dict, Any
import numpy as np

from analytics.regime.rr_by_regime import RRByRegime
from analytics.regime.rr_trend_by_year import RRTrendByYear
from analytics.regime.bear_rr_sensitivity import BearRRSensitivity


class EdgeReport:
    """
    Consolida estudos estruturais e calcula score institucional de edge.

    Componentes avaliados:
    - Expectancy Bull
    - Expectancy Bear
    - Robustez temporal
    - Estabilidade do RR em regime Bear
    """

    @staticmethod
    def generate(
        df_execution,
        df_macro
    ) -> Dict[str, Any]:

        # ==============================
        # Regime Edge
        # ==============================

        regime_results = RRByRegime.analyze(df_execution, df_macro)

        bull_edge = regime_results.get("bull", {}).get("expectancy", 0.0)
        bear_edge = regime_results.get("bear", {}).get("expectancy", 0.0)

        # ==============================
        # Robustez Temporal
        # ==============================

        yearly_results = RRTrendByYear.analyze(df_execution, df_macro)

        yearly_expectancies = [
            v.get("expectancy", 0.0)
            for v in yearly_results.values()
        ]

        if yearly_expectancies:
            temporal_stability = float(
                np.mean([1.0 if e > 0 else 0.0 for e in yearly_expectancies])
            )
        else:
            temporal_stability = 0.0

        # ==============================
        # Sensibilidade Bear (RR Sweep)
        # ==============================

        bear_sens = BearRRSensitivity.analyze(df_execution, df_macro)

        bear_expectancies = [
            v.get("expectancy", 0.0)
            for v in bear_sens.values()
        ]

        if bear_expectancies:
            bear_stability = float(
                np.mean([1.0 if e > 0 else 0.0 for e in bear_expectancies])
            )
        else:
            bear_stability = 0.0

        # ==============================
        # Score Final
        # ==============================

        components = [
            max(bull_edge, 0.0),
            max(bear_edge, 0.0),
            temporal_stability,
            bear_stability
        ]

        overall_score = float(np.mean(components))

        decision = "TRADEABLE" if overall_score > 0.55 else "NOT_TRADEABLE"

        return {
            "bull_edge": float(bull_edge),
            "bear_edge": float(bear_edge),
            "temporal_stability_score": temporal_stability,
            "bear_rr_stability": bear_stability,
            "overall_edge_score": overall_score,
            "decision": decision
        }

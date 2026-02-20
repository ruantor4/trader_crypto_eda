import pandas as pd
import numpy as np
from scipy.stats import pointbiserialr


class FeatureValidator:
    """
    Valida poder preditivo de features contra target binário.

    Métricas utilizadas:
        - Correlação ponto-biserial
        - Separação média entre wins e losses
        - Estabilidade temporal
        - Information Value (aproximação)

    Classificação final:
        STRONG / WEAK / USELESS
    """

    @staticmethod
    def validate(
        df: pd.DataFrame,
        features: list,
        target_col: str = "target"
    ) -> dict:

        df = df.copy()
        df = df[df[target_col].notna()]

        results = {}

        for feature in features:

            if feature not in df.columns:
                continue

            feature_series = df[feature].dropna()
            aligned = df.loc[feature_series.index]

            if aligned.empty:
                continue

            y = aligned[target_col]
            x = aligned[feature]

            # ======================================================
            # 1️⃣ Correlação ponto-biserial
            # ======================================================

            try:
                corr, _ = pointbiserialr(y, x)
            except Exception:
                corr = 0.0

            corr = 0.0 if np.isnan(corr) else corr

            # ======================================================
            # 2️⃣ Separação entre wins e losses
            # ======================================================

            win_mean = x[y == 1].mean()
            loss_mean = x[y == 0].mean()

            separation = abs(win_mean - loss_mean)

            # ======================================================
            # 3️⃣ Estabilidade temporal
            # ======================================================

            if "timestamp" in aligned.columns:
                aligned["year"] = aligned["timestamp"].dt.year
                yearly_corrs = []

                for _, group in aligned.groupby("year"):
                    if group[target_col].nunique() < 2:
                        continue
                    try:
                        c, _ = pointbiserialr(
                            group[target_col],
                            group[feature]
                        )
                        if not np.isnan(c):
                            yearly_corrs.append(c)
                    except Exception:
                        continue

                if yearly_corrs:
                    stability = np.mean(
                        [1 if abs(c) > 0.02 else 0 for c in yearly_corrs]
                    )
                else:
                    stability = 0.0
            else:
                stability = 0.0

            # ======================================================
            # 4️⃣ Information Value (simplificado)
            # ======================================================

            try:
                bins = pd.qcut(x, q=5, duplicates="drop")
                grouped = pd.DataFrame({
                    "feature": bins,
                    "target": y
                })

                iv = 0.0

                for _, grp in grouped.groupby("feature"):
                    good = (grp["target"] == 1).sum()
                    bad = (grp["target"] == 0).sum()

                    if good == 0 or bad == 0:
                        continue

                    dist_good = good / (y == 1).sum()
                    dist_bad = bad / (y == 0).sum()

                    iv += (dist_good - dist_bad) * np.log(
                        dist_good / dist_bad
                    )

            except Exception:
                iv = 0.0

            # ======================================================
            # 5️⃣ Score final
            # ======================================================

            score = (
                abs(corr) * 0.4 +
                separation * 0.2 +
                stability * 0.2 +
                iv * 0.2
            )

            if score > 0.25:
                classification = "STRONG"
            elif score > 0.12:
                classification = "WEAK"
            else:
                classification = "USELESS"

            results[feature] = {
                "correlation": float(corr),
                "separation": float(separation),
                "stability": float(stability),
                "information_value": float(iv),
                "score": float(score),
                "classification": classification
            }

        return results

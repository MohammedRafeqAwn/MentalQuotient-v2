from pathlib import Path
from typing import Any

import joblib
import pandas as pd


class MentalHealthPredictor:
    """Inference engine combining ML risk scoring with behavioral pattern feedback."""

    def __init__(self, model_path: str | Path = "artifacts/best_model.joblib") -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model artifact not found at '{self.model_path}'. Run train.py first."
            )
        self.pipeline = joblib.load(self.model_path)

    def predict(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Run model inference and generate personalized behavioral insights."""
        raw_name = str(input_data.get("user_name") or "").strip()
        features_only = {k: v for k, v in input_data.items() if k != "user_name"}
        features_df = pd.DataFrame([features_only])

        prediction = int(self.pipeline.predict(features_df)[0])
        probabilities = self.pipeline.predict_proba(features_df)[0]
        depression_prob = round(float(probabilities[1]) * 100, 2)

        status = "Depressed (High Risk)" if prediction == 1 else "Safe (Low Risk)"
        risk_factors, recommendations = self._analyze_behavioral_patterns(
            features_only, prediction, raw_name
        )

        return {
            "prediction": prediction,
            "status": status,
            "depression_probability": depression_prob,
            "risk_factors": risk_factors,
            "recommendations": recommendations,
        }

    def _analyze_behavioral_patterns(
        self, data: dict[str, Any], prediction: int, name: str
    ) -> tuple[list[str], list[str]]:
        """Synthesize objective behavioral insights and practical recommendations."""
        patterns: list[str] = []
        interventions: list[str] = []

        sleep = float(data["sleep_hours"])
        screen_before_sleep = float(data["screen_time_before_sleep"])
        social_hours = float(data["daily_social_media_hours"])
        addiction = int(data["addiction_level"])
        stress = int(data["stress_level"])
        anxiety = int(data["anxiety_level"])
        social_interaction = str(data["social_interaction_level"]).lower()
        gpa = float(data["academic_performance"])
        activity = float(data["physical_activity"])

        if sleep < 6.5 and screen_before_sleep >= 1.5:
            patterns.append(
                f"Your reported sleep duration ({sleep:.1f} hrs) is below the recommended range, "
                f"combined with {screen_before_sleep:.1f} hrs of screen use before bed, which is "
                "associated with reduced sleep quality."
            )
            interventions.append(
                "Try setting screens aside 45 to 60 minutes before bedtime and keeping a consistent "
                "wake-up schedule to support better rest."
            )
        elif sleep < 6.5:
            patterns.append(
                f"Your reported sleep duration ({sleep:.1f} hrs) indicates insufficient rest, "
                "which can make daily academic and personal tasks feel more demanding."
            )
            interventions.append(
                "Aim to gradually increase your nightly sleep toward 7.5 to 8 hours in a quiet, "
                "comfortable environment."
            )

        if social_hours >= 5.0 or addiction >= 7:
            patterns.append(
                f"High daily social media usage ({social_hours:.1f} hrs/day) and screen dependency "
                f"score ({addiction}/10) are linked to mental fatigue and reduced focus."
            )
            interventions.append(
                "Consider setting a daily usage limit under 3.5 hours and replacing passive scrolling "
                "with an offline hobby or structured activity."
            )

        if (stress >= 7 or anxiety >= 7) and social_interaction == "low":
            patterns.append(
                f"Elevated self-reported stress ({stress}/10) or anxiety ({anxiety}/10) combined "
                "with low offline social interaction can intensify feelings of pressure."
            )
            interventions.append(
                "Consider reaching out to a trusted friend, family member, or school counselor this "
                "week, and set aside 10 minutes daily for quiet relaxation."
            )
        elif stress >= 7 or anxiety >= 7:
            patterns.append(
                f"Your self-reported stress ({stress}/10) or anxiety ({anxiety}/10) levels are "
                "elevated, indicating sustained daily strain."
            )
            interventions.append(
                "Set aside 10 minutes each day for paced breathing or a calming routine, and consider "
                "talking with a school counselor or trusted adult."
            )

        if activity < 0.7 and (stress >= 6 or anxiety >= 6):
            patterns.append(
                f"Low daily physical activity ({activity:.1f} hrs/day) alongside elevated stress or "
                "anxiety reduces opportunities for healthy tension relief."
            )
            interventions.append(
                "Adding 30 minutes of brisk walking, cycling, or light exercise to your daily routine "
                "can help support mood and energy."
            )

        if gpa < 2.8 and (stress >= 6 or sleep < 6.5):
            patterns.append(
                f"Lower academic performance ({gpa:.2f} GPA) combined with limited sleep or elevated "
                "stress suggests difficulty maintaining study focus."
            )
            interventions.append(
                "Try breaking study sessions into 25-minute focused blocks with short breaks instead "
                "of long late-night study sessions."
            )

        if prediction == 1 and not patterns:
            patterns.append(
                "Although individual indicators appear moderate, their combined pattern aligns with "
                "the elevated-risk profile identified by the screening model."
            )
            interventions.append(
                "Maintain a consistent sleep and screen routine, and consider checking in with a "
                "school counselor for supportive guidance."
            )

        if not patterns:
            greeting = f"Great news, {name} — " if name else "Great news — "
            advice_intro = (
                f"Keep up the great work, {name}! "
                if name
                else "Keep up the great work! "
            )
            patterns.append(
                f"{greeting}your sleep, digital habits, and self-reported indicators reflect a "
                "balanced daily routine."
            )
            interventions.append(
                f"{advice_intro}Continue maintaining consistent sleep, regular physical activity, "
                "and supportive offline relationships."
            )
            return patterns, interventions

        if name:
            patterns[0] = f"{name}, {patterns[0][0].lower()}{patterns[0][1:]}"
            interventions[0] = (
                f"{name}, consider starting with this step: "
                f"{interventions[0][0].lower()}{interventions[0][1:]}"
            )

        return patterns, interventions

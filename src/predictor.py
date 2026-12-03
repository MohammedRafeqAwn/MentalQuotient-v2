from pathlib import Path
from typing import Any

import joblib
import pandas as pd


class MentalHealthPredictor:
    """Inference engine combining ML risk scoring with conversational clinical feedback."""

    def __init__(self, model_path: str | Path = "artifacts/best_model.joblib") -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model artifact not found at '{self.model_path}'. Run train.py first."
            )
        self.pipeline = joblib.load(self.model_path)

    def predict(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Run model inference and generate personalized doctor-style insights."""
        raw_name = str(input_data.get("user_name") or "").strip()
        features_only = {k: v for k, v in input_data.items() if k != "user_name"}
        features_df = pd.DataFrame([features_only])

        prediction = int(self.pipeline.predict(features_df)[0])
        probabilities = self.pipeline.predict_proba(features_df)[0]
        depression_prob = round(float(probabilities[1]) * 100, 2)

        status = "Depressed (High Risk)" if prediction == 1 else "Safe (Low Risk)"
        risk_factors, recommendations = self._analyze_clinical_patterns(
            features_only, prediction, raw_name
        )

        return {
            "prediction": prediction,
            "status": status,
            "depression_probability": depression_prob,
            "risk_factors": risk_factors,
            "recommendations": recommendations,
        }

    def _analyze_clinical_patterns(
        self, data: dict[str, Any], prediction: int, name: str
    ) -> tuple[list[str], list[str]]:
        """Synthesize conversational insights and actionable recommendations."""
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
                "Your sleep cycle (circadian rhythm) is currently disrupted because looking at screens "
                "late at night blocks melatonin—the natural hormone your brain needs for deep recovery."
            )
            interventions.append(
                "Give your brain a 'digital sunset' by putting your phone away 45 to 60 minutes before bed, "
                "and wake up at a fixed time daily to reset your energy."
            )
        elif sleep < 6.5:
            patterns.append(
                "You are carrying cumulative sleep debt, which lowers your emotional resilience and makes "
                "everyday pressures feel harder to handle."
            )
            interventions.append(
                "Gradually extend your nightly sleep toward 7.5 to 8 hours in a quiet, dark room so your "
                "nervous system can fully recharge."
            )

        if social_hours >= 5.0 or addiction >= 7:
            patterns.append(
                "Spending long hours scrolling on social media is overstimulating your brain's reward system "
                "(dopamine overload), leaving you mentally drained and distracted."
            )
            interventions.append(
                "Set a daily app limit of under 3.5 hours and replace passive scrolling with an offline "
                "hobby or activity you genuinely enjoy."
            )

        if (stress >= 7 or anxiety >= 7) and social_interaction == "low":
            patterns.append(
                "You are carrying high levels of stress and anxiety while staying disconnected from real-world "
                "social support, which makes emotional pressure feel much heavier."
            )
            interventions.append(
                "Do not carry this pressure alone—schedule time this week to talk face-to-face with a trusted "
                "friend, family member, or counselor, and practice 10 minutes of deep breathing daily."
            )
        elif stress >= 7 or anxiety >= 7:
            patterns.append(
                "Your body is in a sustained state of psychological tension (hyperarousal), keeping stress "
                "hormones elevated and risking emotional exhaustion."
            )
            interventions.append(
                "Take 10 minutes each day for structured relaxation such as slow box breathing, and consider "
                "sharing what is on your mind with a school counselor."
            )

        if activity < 0.7 and (stress >= 6 or anxiety >= 6):
            patterns.append(
                "With low daily physical activity, stress hormones remain built up in your body instead of "
                "being released naturally through mood-boosting endorphins."
            )
            interventions.append(
                "Add 30 minutes of brisk walking, cycling, or sports to your daily routine; physical movement "
                "acts as a natural reset button for stress."
            )

        if gpa < 2.8 and (stress >= 6 or sleep < 6.5):
            patterns.append(
                "Sleep deficit and emotional strain are creating cognitive overload, which is directly "
                "affecting your focus and academic performance."
            )
            interventions.append(
                "Break your studying into 25-minute focused sessions (Pomodoro technique) with short breaks "
                "instead of exhausting late-night study marathons."
            )

        if prediction == 1 and not patterns:
            patterns.append(
                "Although your individual habits look moderate on the surface, their combined pattern aligns "
                "with elevated emotional vulnerability detected by the AI model."
            )
            interventions.append(
                "Keep a steady sleep and screen routine, and check in with a school counselor for proactive support."
            )

        if not patterns:
            greeting = f"Great news, {name} — " if name else "Great news — "
            advice_intro = (
                f"Keep up the great work, {name}! "
                if name
                else "Keep up the great work! "
            )
            patterns.append(
                f"{greeting}your sleep, digital habits, and emotional indicators reflect a healthy, "
                "well-balanced lifestyle."
            )
            interventions.append(
                f"{advice_intro}Continue prioritizing consistent sleep, regular physical activity, and "
                "meaningful offline relationships to protect your wellbeing."
            )
            return patterns, interventions

        if name:
            patterns[0] = f"{name}, {patterns[0][0].lower()}{patterns[0][1:]}"
            interventions[0] = (
                f"{name}, I advise you to {interventions[0][0].lower()}{interventions[0][1:]}"
            )

        return patterns, interventions

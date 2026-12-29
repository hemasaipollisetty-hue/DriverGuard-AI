"""Temporal risk fusion engine with explainable scoring and cooldown anti-spam gating."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from backend.app.config import (
    ALCOHOL_DISCLAIMER,
    CARDIAC_DISTRESS_DISCLAIMER,
    ThresholdConfig,
    settings,
)
from backend.app.detectors.types import AlcoholResult, DistressResult, DrowsinessResult


@dataclass
class AlertTrigger:
    category: str  # drowsiness | alcohol_risk | cardiac_distress
    severity: str  # warning | high | critical
    risk_score: float
    confidence: float
    summary: str
    explanation: Dict[str, Any]
    disclaimer: str = ""


@dataclass
class RiskAssessment:
    overall_score: float
    raw_score: float
    level: str  # normal | warning | high | critical
    primary_category: Optional[str]
    contributions: Dict[str, float]
    reasons: List[str]
    triggers: List[AlertTrigger] = field(default_factory=list)
    disclaimers: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_score": round(self.overall_score, 2),
            "raw_score": round(self.raw_score, 2),
            "level": self.level,
            "primary_category": self.primary_category,
            "contributions": {k: round(v, 2) for k, v in self.contributions.items()},
            "reasons": list(self.reasons),
            "disclaimers": dict(self.disclaimers),
            "triggered_alerts": [
                {
                    "category": tr.category,
                    "severity": tr.severity,
                    "risk_score": round(tr.risk_score, 2),
                    "confidence": round(tr.confidence, 2),
                    "summary": tr.summary,
                    "disclaimer": tr.disclaimer,
                }
                for tr in self.triggers
            ],
        }


class RiskEngine:
    """Combines drowsiness, alcohol-risk, and distress scores with EMA smoothing and cooldowns."""

    def __init__(self, thresholds: Optional[ThresholdConfig] = None):
        self.t = thresholds or settings.thresholds
        self._ema_score: float = 0.0
        self._initialized: bool = False
        self._last_trigger_ts: Dict[str, float] = {}

    def reset(self) -> None:
        self._ema_score = 0.0
        self._initialized = False
        self._last_trigger_ts.clear()

    def _severity_for(self, score: float) -> str:
        if score >= self.t.critical_score:
            return "critical"
        if score >= self.t.high_score:
            return "high"
        if score >= self.t.warning_score:
            return "warning"
        return "normal"

    def _can_trigger(self, category: str, timestamp: float) -> bool:
        last = self._last_trigger_ts.get(category)
        if last is None:
            return True
        return (timestamp - last) >= self.t.incident_cooldown_sec

    def evaluate(
        self,
        timestamp: float,
        drowsiness: DrowsinessResult,
        alcohol: AlcoholResult,
        distress: DistressResult,
    ) -> RiskAssessment:
        # Weighted combination + dominant peak protection so a critical distress event is never diluted
        weighted_sum = 0.40 * drowsiness.score + 0.25 * alcohol.score + 0.35 * distress.score
        dominant_peak = max(drowsiness.score, alcohol.score, distress.score)
        raw_score = max(0.0, min(100.0, max(weighted_sum, 0.90 * dominant_peak)))

        if not self._initialized:
            self._ema_score = raw_score
            self._initialized = True
        else:
            alpha = self.t.risk_ema_alpha
            self._ema_score = alpha * raw_score + (1.0 - alpha) * self._ema_score

        level = self._severity_for(self._ema_score)

        # Contributions reflect proportional shares of the current instantaneous risk
        total_parts = max(1e-6, drowsiness.score + alcohol.score + distress.score)
        if drowsiness.score + alcohol.score + distress.score < 1.0:
            contributions = {"drowsiness": 0.0, "alcohol_risk": 0.0, "cardiac_distress": 0.0}
            primary_category = None
        else:
            contributions = {
                "drowsiness": (drowsiness.score / total_parts) * 100.0,
                "alcohol_risk": (alcohol.score / total_parts) * 100.0,
                "cardiac_distress": (distress.score / total_parts) * 100.0,
            }
            scores_map = {
                "drowsiness": drowsiness.score,
                "alcohol_risk": alcohol.score,
                "cardiac_distress": distress.score,
            }
            primary_category = max(scores_map, key=scores_map.get)

        reasons: List[str] = []
        for r in drowsiness.reasons + alcohol.reasons + distress.reasons:
            if r not in reasons:
                reasons.append(r)

        triggers: List[AlertTrigger] = []

        # Drowsiness trigger
        if drowsiness.score >= 52.0 and self._can_trigger("drowsiness", timestamp):
            sev = "critical" if drowsiness.score >= 80.0 else ("high" if drowsiness.score >= 65.0 else "warning")
            triggers.append(
                AlertTrigger(
                    category="drowsiness",
                    severity=sev,
                    risk_score=drowsiness.score,
                    confidence=0.90 if drowsiness.engine == "mediapipe_face_mesh" else 0.70,
                    summary=drowsiness.reasons[0] if drowsiness.reasons else "Driver drowsiness detected",
                    explanation=drowsiness.to_dict(),
                )
            )
            self._last_trigger_ts["drowsiness"] = timestamp

        # Alcohol-related visual risk trigger (requires >= 2 indicators & >= 60 score)
        if alcohol.status == "suspected_impairment_risk" and self._can_trigger("alcohol_risk", timestamp):
            sev = "high" if alcohol.score >= 70.0 else "warning"
            triggers.append(
                AlertTrigger(
                    category="alcohol_risk",
                    severity=sev,
                    risk_score=alcohol.score,
                    confidence=0.80 if alcohol.engine == "yolo_custom" else 0.55,
                    summary=(
                        alcohol.reasons[0]
                        if alcohol.reasons
                        else "Multiple suspected alcohol-related impairment cues detected"
                    ),
                    explanation=alcohol.to_dict(),
                    disclaimer=ALCOHOL_DISCLAIMER,
                )
            )
            self._last_trigger_ts["alcohol_risk"] = timestamp

        # Potential cardiac/medical distress trigger
        if distress.status in {"possible_distress", "emergency_alert"} and self._can_trigger(
            "cardiac_distress", timestamp
        ):
            sev = "critical" if distress.status == "emergency_alert" else "high"
            triggers.append(
                AlertTrigger(
                    category="cardiac_distress",
                    severity=sev,
                    risk_score=distress.score,
                    confidence=0.82 if distress.engine == "mediapipe_pose_and_motion" else 0.65,
                    summary=(
                        distress.reasons[0]
                        if distress.reasons
                        else "Possible posture/unresponsiveness distress pattern detected"
                    ),
                    explanation=distress.to_dict(),
                    disclaimer=CARDIAC_DISTRESS_DISCLAIMER,
                )
            )
            self._last_trigger_ts["cardiac_distress"] = timestamp

        return RiskAssessment(
            overall_score=self._ema_score,
            raw_score=raw_score,
            level=level,
            primary_category=primary_category,
            contributions=contributions,
            reasons=reasons[:8],
            triggers=triggers,
            disclaimers={
                "alcohol_risk": ALCOHOL_DISCLAIMER,
                "cardiac_distress": CARDIAC_DISTRESS_DISCLAIMER,
            },
        )

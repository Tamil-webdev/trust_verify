from dataclasses import dataclass

@dataclass
class MultiLayerDecision:
    status: str
    final_score: float
    liveness_percent: int
    motion_naturalness: int
    screen_rejection: int
    skin_similarity: int

class DecisionEngine:
    def __init__(self):
        # Weights for visual-only layers
        self.weights = {
            'motion': 0.4,
            'screen': 0.3,
            'texture': 0.3
        }

    def decide(self, 
               motion_conf: float, 
               screen_conf: float, 
               texture_conf: float) -> MultiLayerDecision:
        
        # Calculate final weighted score (Continuous)
        final_score = (
            motion_conf * self.weights['motion'] +
            screen_conf * self.weights['screen'] +
            texture_conf * self.weights['texture']
        )

        # Convert to 0-100 percentages as requested
        motion_pct = int(motion_conf * 100)
        screen_pct = int(screen_conf * 100)
        texture_pct = int(texture_conf * 100)
        liveness_pct = int(final_score * 100)

        # Verdict logic
        # Binary decision to avoid lingering UNCERTAIN states.
        if final_score >= 0.5:
            status = "VERIFIED HUMAN"
        else:
            status = "SPOOF DETECTED"

        return MultiLayerDecision(
            status=status,
            final_score=final_score,
            liveness_percent=liveness_pct,
            motion_naturalness=motion_pct,
            screen_rejection=screen_pct,
            skin_similarity=texture_pct
        )

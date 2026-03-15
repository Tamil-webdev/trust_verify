import cv2
import numpy as np

class MotionDetector:
    def __init__(self, history_size: int = 20, target_size: int = 120):
        self.prev_gray = None
        self.motion_history = []
        self.history_size = history_size
        self.target_size = target_size

    def analyze(self, frame_bgr: np.ndarray, roi_bbox: tuple) -> float:
        """
        Analyzes motion in the ROI using Optical Flow.
        Returns a confidence score (0.0 to 1.0) where 1.0 is natural human motion.
        """
        x1, y1, x2, y2 = roi_bbox
        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            print("Warning: Motion analysis - empty ROI")
            return 0.5
            
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # Normalize ROI size to keep optical flow stable even if bbox jitters.
        if self.target_size:
            gray_roi = cv2.resize(gray_roi, (self.target_size, self.target_size), interpolation=cv2.INTER_AREA)
        
        if self.prev_gray is None or self.prev_gray.shape != gray_roi.shape:
            self.prev_gray = gray_roi
            # Seed history to avoid being stuck at 0.5 forever.
            self.motion_history.append(0.0)
            if len(self.motion_history) > self.history_size:
                self.motion_history.pop(0)
            return 0.5

        # Calculate Farneback Optical Flow
        flow = cv2.calcOpticalFlowFarneback(self.prev_gray, gray_roi, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        avg_motion = np.mean(mag)
        
        # Prevent NaN in motion calculation
        avg_motion = np.nan_to_num(avg_motion, nan=0.0)
        
        self.motion_history.append(avg_motion)
        if len(self.motion_history) > self.history_size:
            self.motion_history.pop(0)

        self.prev_gray = gray_roi

        # 1. Warm-up Validation: Need enough history for reliable stats
        if len(self.motion_history) < 10:
            return 0.5
            
        recent_avg = np.mean(self.motion_history)
        recent_std = np.std(self.motion_history)
        
        # Safeguard stats
        recent_avg = np.nan_to_num(recent_avg, nan=0.0)
        recent_std = np.nan_to_num(recent_std, nan=0.0)

        print(f"Motion Stats: history={len(self.motion_history)}, avg={recent_avg:.3f}, std={recent_std:.3f}")

        # Deep Analysis: Micro-motion vs Static vs Jerky
        if recent_avg < 0.02:
            score = 0.1
        elif 0.05 < recent_avg < 0.8:
            if recent_std < 0.5:
                score = 0.95
            else:
                score = 0.7
        elif recent_std > 1.5:
            score = 0.2
        else:
            score = float(np.clip(1.0 - (recent_avg / 5.0), 0.3, 0.6))
            
        return float(np.clip(score, 0.0, 1.0))

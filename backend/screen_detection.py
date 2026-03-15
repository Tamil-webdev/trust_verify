import cv2
import numpy as np

class ScreenDetector:
    """
    Detects screen artifacts like moiré patterns and unnatural sharpness.
    """
    def detect(self, frame_bgr: np.ndarray, roi_bbox: tuple) -> float:
        """
        Returns a 'Liveness Confidence' score from 0.0 to 1.0.
        """
        x1, y1, x2, y2 = roi_bbox
        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0 or (x2-x1) < 10 or (y2-y1) < 10:
            return 0.5
            
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        # 1. Laplacian Variance
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        laplacian_var = np.nan_to_num(laplacian_var, nan=100.0)
        
        # 2. FFT Analysis
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-7)
        magnitude_spectrum = np.nan_to_num(magnitude_spectrum, nan=0.0)
        
        h, w = gray.shape
        cy, cx = h // 2, w // 2
        magnitude_spectrum[max(0,cy-5):min(h,cy+5), max(0,cx-5):min(w,cx+5)] = 0
        peak_freq = np.max(magnitude_spectrum)
        peak_freq = np.nan_to_num(peak_freq, nan=0.0)

        print(f"Screen Check: var={laplacian_var:.1f}, peak_freq={peak_freq:.1f}")

        screen_conf = 1.0
        if peak_freq > 180:
            denominator = 100.0
            penalty = (peak_freq - 180) / denominator if denominator != 0 else 0
            screen_conf -= penalty
            
        if laplacian_var > 400: screen_conf -= 0.3
        if laplacian_var < 15: screen_conf -= 0.4
            
        return float(np.clip(screen_conf, 0.0, 1.0))

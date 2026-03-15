import cv2
import numpy as np
from skimage.feature import local_binary_pattern

class TextureAnalyzer:
    def analyze(self, frame_bgr: np.ndarray, roi_bbox: tuple) -> float:
        """
        Returns 'Skin Confidence' score from 0.0 to 1.0.
        """
        x1, y1, x2, y2 = roi_bbox
        w, h = x2-x1, y2-y1
        if w < 20 or h < 20:
            return 0.5

        cx, cy = x1 + w//2, y1 + h//2
        patch_size = min(w, h) // 4
        
        roi_patch = frame_bgr[max(0,cy-patch_size):min(frame_bgr.shape[0],cy+patch_size), 
                              max(0,cx-patch_size):min(frame_bgr.shape[1],cx+patch_size)]
        
        if roi_patch.size == 0:
            return 0.5
            
        gray = cv2.cvtColor(roi_patch, cv2.COLOR_BGR2GRAY)
        
        radius = 3
        n_points = 8 * radius
        lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
        
        hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_points + 3), range=(0, n_points + 2))
        hist = hist.astype("float")
        
        denom = hist.sum() + 1e-7
        hist /= denom
        
        entropy = -np.sum(hist * np.log2(hist + 1e-7))
        entropy = np.nan_to_num(entropy, nan=0.0)

        print(f"Texture Check: entropy={entropy:.3f}")

        if 3.0 < entropy < 4.2:
            score = 0.98
        elif entropy < 2.0:
            score = 0.1
        elif entropy > 5.0:
            score = 0.2
        else:
            dist = min(abs(entropy - 3.0), abs(entropy - 4.2))
            score = 1.0 - (dist / 1.5)
            
        return float(np.clip(score, 0.0, 1.0))

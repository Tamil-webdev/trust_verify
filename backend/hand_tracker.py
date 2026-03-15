from typing import List, Tuple

import cv2
import numpy as np
import mediapipe as mp


class HandTracker:
    def __init__(self, max_hands: int = 2, min_detection_conf: float = 0.5, min_tracking_conf: float = 0.5):
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            model_complexity=1,
            min_detection_confidence=min_detection_conf,
            min_tracking_confidence=min_tracking_conf,
        )

    def detect_bboxes(self, frame_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._hands.process(frame_rgb)
        if not result.multi_hand_landmarks:
            return []

        bboxes: List[Tuple[int, int, int, int]] = []
        for landmarks in result.multi_hand_landmarks:
            pts = np.array([(int(lm.x * w), int(lm.y * h)) for lm in landmarks.landmark], dtype=np.int32)
            min_x, min_y = int(np.min(pts[:, 0])), int(np.min(pts[:, 1]))
            max_x, max_y = int(np.max(pts[:, 0])), int(np.max(pts[:, 1]))

            min_x = max(min_x, 0)
            min_y = max(min_y, 0)
            max_x = min(max_x, w - 1)
            max_y = min(max_y, h - 1)

            if max_x > min_x and max_y > min_y:
                bboxes.append((min_x, min_y, max_x, max_y))

        return bboxes

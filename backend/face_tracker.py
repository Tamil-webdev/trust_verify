from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp


@dataclass
class FaceROI:
    forehead: Tuple[int, int, int, int]
    left_cheek: Tuple[int, int, int, int]
    right_cheek: Tuple[int, int, int, int]
    face_bbox: Tuple[int, int, int, int]


class FaceTracker:
    def __init__(self, max_faces: int = 1, min_detection_conf: float = 0.5, min_tracking_conf: float = 0.5):
        self._mp_face_mesh = mp.solutions.face_mesh
        self._mp_face_detection = mp.solutions.face_detection
        self._face_mesh = self._mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=max_faces,
            refine_landmarks=True,
            min_detection_confidence=min_detection_conf,
            min_tracking_confidence=min_tracking_conf,
        )
        # Fallback detector for steep angles / partial faces
        self._face_detection = self._mp_face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=min_detection_conf,
        )

    def detect(self, frame_bgr: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[FaceROI]]:
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._face_mesh.process(frame_rgb)
        if not result.multi_face_landmarks:
            # Fallback to FaceDetection to get a bbox when landmarks fail
            det = self._face_detection.process(frame_rgb)
            if not det.detections:
                print("DEBUG: Face mesh and detection failed")
                return None, None
            print("DEBUG: Face detection fallback worked")
            d = det.detections[0]
            box = d.location_data.relative_bounding_box
            min_x = int(box.xmin * w)
            min_y = int(box.ymin * h)
            max_x = int((box.xmin + box.width) * w)
            max_y = int((box.ymin + box.height) * h)

            min_x = max(min_x, 0)
            min_y = max(min_y, 0)
            max_x = min(max_x, w - 1)
            max_y = min(max_y, h - 1)

            face_w = max_x - min_x
            face_h = max_y - min_y
            if face_w <= 0 or face_h <= 0:
                return None, None

            fh_x1 = int(min_x + 0.2 * face_w)
            fh_x2 = int(max_x - 0.2 * face_w)
            fh_y1 = int(min_y)
            fh_y2 = int(min_y + 0.25 * face_h)

            lc_x1 = int(min_x + 0.05 * face_w)
            lc_x2 = int(min_x + 0.35 * face_w)
            lc_y1 = int(min_y + 0.45 * face_h)
            lc_y2 = int(min_y + 0.75 * face_h)

            rc_x1 = int(max_x - 0.35 * face_w)
            rc_x2 = int(max_x - 0.05 * face_w)
            rc_y1 = lc_y1
            rc_y2 = lc_y2

            roi = FaceROI(
                forehead=(fh_x1, fh_y1, fh_x2, fh_y2),
                left_cheek=(lc_x1, lc_y1, lc_x2, lc_y2),
                right_cheek=(rc_x1, rc_y1, rc_x2, rc_y2),
                face_bbox=(min_x, min_y, max_x, max_y),
            )
            return None, roi

        landmarks = result.multi_face_landmarks[0]
        pts = np.array([(int(lm.x * w), int(lm.y * h)) for lm in landmarks.landmark], dtype=np.int32)
        min_x, min_y = int(np.min(pts[:, 0])), int(np.min(pts[:, 1]))
        max_x, max_y = int(np.max(pts[:, 0])), int(np.max(pts[:, 1]))

        min_x = max(min_x, 0)
        min_y = max(min_y, 0)
        max_x = min(max_x, w - 1)
        max_y = min(max_y, h - 1)

        face_w = max_x - min_x
        face_h = max_y - min_y
        if face_w <= 0 or face_h <= 0:
            return None, None

        fh_x1 = int(min_x + 0.2 * face_w)
        fh_x2 = int(max_x - 0.2 * face_w)
        fh_y1 = int(min_y)
        fh_y2 = int(min_y + 0.25 * face_h)

        lc_x1 = int(min_x + 0.05 * face_w)
        lc_x2 = int(min_x + 0.35 * face_w)
        lc_y1 = int(min_y + 0.45 * face_h)
        lc_y2 = int(min_y + 0.75 * face_h)

        rc_x1 = int(max_x - 0.35 * face_w)
        rc_x2 = int(max_x - 0.05 * face_w)
        rc_y1 = lc_y1
        rc_y2 = lc_y2

        roi = FaceROI(
            forehead=(fh_x1, fh_y1, fh_x2, fh_y2),
            left_cheek=(lc_x1, lc_y1, lc_x2, lc_y2),
            right_cheek=(rc_x1, rc_y1, rc_x2, rc_y2),
            face_bbox=(min_x, min_y, max_x, max_y),
        )

        return pts, roi

    @staticmethod
    def build_roi_mask(frame_shape: Tuple[int, int], roi: FaceROI) -> np.ndarray:
        h, w = frame_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        for (x1, y1, x2, y2) in [roi.forehead, roi.left_cheek, roi.right_cheek]:
            x1 = max(0, min(w - 1, x1))
            x2 = max(0, min(w - 1, x2))
            y1 = max(0, min(h - 1, y1))
            y2 = max(0, min(h - 1, y2))
            if x2 > x1 and y2 > y1:
                cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
        return mask

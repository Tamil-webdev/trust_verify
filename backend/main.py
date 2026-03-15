import threading
import time
from pathlib import Path
from typing import Any, Dict, Generator, Tuple
import tempfile

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .face_tracker import FaceTracker
from .motion_detection import MotionDetector
from .screen_detection import ScreenDetector
from .texture_analysis import TextureAnalyzer
from .hand_tracker import HandTracker
from .decision_engine import DecisionEngine

app = FastAPI(title='TrustVerify')
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

backend_dir = Path(__file__).resolve().parent
frontend_dist = backend_dir.parent / 'frontend' / 'dist'
frontend_index = frontend_dist / 'index.html'

if (frontend_dist / 'assets').exists():
    app.mount('/assets', StaticFiles(directory=str(frontend_dist / 'assets')), name='assets')


def _find_camera() -> Tuple[cv2.VideoCapture | None, int]:
    backends = [cv2.CAP_ANY, getattr(cv2, "CAP_DSHOW", 0), getattr(cv2, "CAP_MSMF", 0)]
    indices = [0, 1, 2]
    for backend in backends:
        for index in indices:
            print(f"DEBUG: Trying camera index {index} with backend {backend}")
            cam = cv2.VideoCapture(index, backend)
            if cam.isOpened():
                # Try without aggressive sets first to see if it fixes the static
                ret, _ = cam.read()
                if ret:
                    print(f"DEBUG: Success! Using camera {index} with backend {backend}")
                    return cam, index
            cam.release()
    return None, -1

cap, camera_index = _find_camera()
cap_lock = threading.Lock()
frame_lock = threading.Lock()
process_lock = threading.Lock()
latest_frame: np.ndarray | None = None
stop_event = threading.Event()

face_tracker = FaceTracker()
motion_detector = MotionDetector()
screen_detector = ScreenDetector()
texture_analyzer = TextureAnalyzer()
hand_tracker = HandTracker()
decision_engine = DecisionEngine()

state_lock = threading.Lock()
latest_status: Dict[str, Any] = {
    'status': 'SCANNING...',
    'motion_naturalness': 0,
    'screen_rejection': 0,
    'skin_similarity': 0,
    'hand_presence': 0,
    'hand_occlusion': 0,
    'liveness_percent': 0,
    'final_score': 0.0
}

prev_time = time.time()
fps = 30.0
frame_count = 0
signal_buffer: list[float] = []
signal_lock = threading.Lock()
liveness_buffer: list[float] = []
liveness_lock = threading.Lock()
prev_landmarks: np.ndarray | None = None
prev_ear: float | None = None
blink_cooldown = 0
blink_lock = threading.Lock()


def _bbox_intersection_ratio(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    area_a = float(max(1, (ax2 - ax1) * (ay2 - ay1)))
    return float(np.clip(inter / area_a, 0.0, 1.0))


def _frame_obstruction_score(frame_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    lap_var = float(np.nan_to_num(lap_var, nan=0.0))
    mean_val = float(np.mean(gray))

    # Low texture or extreme brightness often indicates obstruction
    texture_score = 1.0 - float(np.clip(lap_var / 25.0, 0.0, 1.0))
    bright_score = 0.0
    if mean_val < 25 or mean_val > 230:
        bright_score = 0.6
    elif mean_val < 40 or mean_val > 210:
        bright_score = 0.3

    return float(np.clip(max(texture_score, bright_score), 0.0, 1.0))


def _compute_hand_occlusion(
    frame_bgr: np.ndarray,
    face_bbox: Tuple[int, int, int, int] | None,
    hand_bboxes: list[Tuple[int, int, int, int]],
) -> float:
    h, w = frame_bgr.shape[:2]
    frame_area = float(max(1, h * w))
    hand_area_ratio = 0.0
    overlap_ratio = 0.0

    for hb in hand_bboxes:
        hx1, hy1, hx2, hy2 = hb
        hand_area_ratio += float(max(0, (hx2 - hx1) * (hy2 - hy1))) / frame_area
        if face_bbox is not None:
            overlap_ratio = max(overlap_ratio, _bbox_intersection_ratio(face_bbox, hb))

    hand_area_ratio = float(np.clip(hand_area_ratio, 0.0, 1.0))
    obstruction_score = _frame_obstruction_score(frame_bgr)

    # Combine: if hand covers face or large area, or frame is obstructed.
    return float(np.clip(max(hand_area_ratio, overlap_ratio, obstruction_score), 0.0, 1.0))


def _eye_aspect_ratio(pts: np.ndarray) -> float:
    # pts: 6x2 for one eye
    if pts.shape[0] != 6:
        return 0.0
    p1, p2, p3, p4, p5, p6 = pts
    vert1 = np.linalg.norm(p2 - p6)
    vert2 = np.linalg.norm(p3 - p5)
    horiz = np.linalg.norm(p1 - p4)
    if horiz <= 1e-6:
        return 0.0
    return float((vert1 + vert2) / (2.0 * horiz))


def _detect_blink(landmarks: np.ndarray) -> bool:
    # Mediapipe FaceMesh eye landmarks
    left_idx = [33, 160, 158, 133, 153, 144]
    right_idx = [362, 385, 387, 263, 373, 380]
    try:
        left_eye = landmarks[left_idx]
        right_eye = landmarks[right_idx]
    except Exception:
        return False

    left_ear = _eye_aspect_ratio(left_eye)
    right_ear = _eye_aspect_ratio(right_eye)
    ear = (left_ear + right_ear) / 2.0

    global prev_ear, blink_cooldown
    blink = False
    with blink_lock:
        if prev_ear is not None:
            # Simple blink detection: significant drop in EAR
            if prev_ear - ear > 0.08 and ear < 0.20 and blink_cooldown == 0:
                blink = True
                blink_cooldown = 8
        prev_ear = ear
        if blink_cooldown > 0:
            blink_cooldown -= 1
    return blink

def process_frame(frame_bgr: np.ndarray, *, bypass_warmup: bool = False) -> np.ndarray:
    global prev_time, fps, frame_count
    frame_count += 1

    global prev_landmarks
    landmarks, roi = face_tracker.detect(frame_bgr)
    if frame_count % 10 == 0:
        print(f"DEBUG: Frame shape={frame_bgr.shape}, Landmarks={landmarks is not None}, ROI={roi is not None}", flush=True)
    hand_bboxes = hand_tracker.detect_bboxes(frame_bgr)

    # Warm-up phase to collect stable signal
    if frame_count < 120 and not bypass_warmup:
        with state_lock:
            latest_status.update({
                'status': 'COLLECTING SIGNAL',
                'motion_naturalness': 0,
                'screen_rejection': 0,
                'skin_similarity': 0,
                'hand_presence': 0,
                'hand_occlusion': 0,
                'liveness_percent': 0,
                'final_score': 0.0
            })
        return frame_bgr
    
    # Persistent types to avoid reset on skipped frames
    with state_lock:
        motion_conf = latest_status.get('motion_naturalness', 50) / 100.0
        screen_conf = latest_status.get('screen_rejection', 50) / 100.0
        texture_conf = latest_status.get('skin_similarity', 50) / 100.0

    if roi is not None:
        # Heavy Analysis Throttling
        if frame_count % 5 == 0:
            motion_conf = motion_detector.analyze(frame_bgr, roi.face_bbox)
            screen_conf = screen_detector.detect(frame_bgr, roi.face_bbox)
            texture_conf = texture_analyzer.analyze(frame_bgr, roi.face_bbox)
    else:
        motion_conf = 0.5
        screen_conf = 0.5
        texture_conf = 0.5

    # Face stability check (reject if too small/far)
    min_area_ratio = 0.03
    face_stable = True
    if roi is not None:
        x1, y1, x2, y2 = roi.face_bbox
        face_area = float(max(1, (x2 - x1) * (y2 - y1)))
        frame_area = float(max(1, frame_bgr.shape[0] * frame_bgr.shape[1]))
        if (face_area / frame_area) < min_area_ratio:
            face_stable = False

    # Landmark-based motion score
    landmark_motion_score = 0.3
    if landmarks is not None:
        if prev_landmarks is not None and prev_landmarks.shape == landmarks.shape:
            movement = float(np.mean(np.abs(landmarks - prev_landmarks)))
            if movement > 0.5:
                landmark_motion_score = 0.8
            else:
                landmark_motion_score = 0.3
        prev_landmarks = landmarks.copy()

    # Blend optical flow motion with landmark-based motion
    motion_score = float(np.clip((motion_conf * 0.6) + (landmark_motion_score * 0.4), 0.0, 1.0))

    # Blink detection bonus
    blink_bonus = 0.2 if (landmarks is not None and _detect_blink(landmarks)) else 0.0

    # rPPG-ish pulse strength proxy (green mean in ROI)
    pulse_strength = 0.0
    if roi is not None and face_stable:
        x1, y1, x2, y2 = roi.face_bbox
        roi_frame = frame_bgr[y1:y2, x1:x2]
        if roi_frame.size > 0:
            green_mean = float(np.mean(roi_frame[:, :, 1]))
            with signal_lock:
                signal_buffer.append(green_mean)
                if len(signal_buffer) > 120:
                    signal_buffer.pop(0)
                recent = signal_buffer[-60:] if len(signal_buffer) >= 60 else signal_buffer
                pulse_strength = float(np.mean(recent) / 255.0) if recent else 0.0
            pulse_strength = float(np.clip(pulse_strength, 0.0, 1.0))

    # rPPG fallback so weak pulse doesn't collapse score
    if pulse_strength < 0.2:
        pulse_strength = 0.3

    texture_score = float(np.clip(texture_conf, 0.0, 1.0))
    screen_score = float(np.clip(screen_conf, 0.0, 1.0))
    
    # Use DecisionEngine for final liveness calculation
    decision = decision_engine.decide(
        motion_conf=motion_score,
        screen_conf=screen_score,
        texture_conf=texture_score
    )

    liveness_score = decision.final_score + blink_bonus

    # Smooth final liveness
    with liveness_lock:
        liveness_buffer.append(liveness_score)
        if len(liveness_buffer) > 15:
            liveness_buffer.pop(0)
        final_liveness = float(np.mean(liveness_buffer))

    # Status thresholds
    if not face_stable:
        status = "FACE TOO FAR"
    elif final_liveness >= 0.50:
        status = "VERIFIED HUMAN"
    else:
        status = "UNCERTAIN" if final_liveness >= 0.35 else "SPOOF DETECTED"

    # Draw Overlays
    if roi is not None:
        x1, y1, x2, y2 = roi.face_bbox
        color = (0, 255, 0) if status == "VERIFIED HUMAN" else (0, 0, 255)
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame_bgr, f"{status} ({final_liveness:.2f})", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    for (hx1, hy1, hx2, hy2) in hand_bboxes:
        cv2.rectangle(frame_bgr, (hx1, hy1), (hx2, hy2), (255, 215, 0), 2)
        cv2.putText(frame_bgr, "HAND", (hx1, max(0, hy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 215, 0), 1)

    hand_presence = 1.0 if hand_bboxes else 0.0
    hand_occlusion = _compute_hand_occlusion(frame_bgr, roi.face_bbox if roi is not None else None, hand_bboxes)

    with state_lock:
        latest_status.update({
            'status': status,
            'motion_naturalness': int(motion_score * 100),
            'screen_rejection': int(screen_score * 100),
            'skin_similarity': int(texture_score * 100),
            'hand_presence': int(hand_presence * 100),
            'hand_occlusion': int(hand_occlusion * 100),
            'liveness_percent': int(final_liveness * 100),
            'final_score': round(float(np.nan_to_num(final_liveness, nan=0.0)), 2)
        })
        
    if frame_count % 30 == 0:
        print("Motion:", motion_score)
        print("Texture:", texture_score)
        print("Pulse:", pulse_strength)
        print("Blink bonus:", blink_bonus)
        print("Final score:", final_liveness)

    return frame_bgr


def _capture_loop() -> None:
    global cap, latest_frame, camera_index
    while not stop_event.is_set():
        with cap_lock:
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                cap, camera_index = _find_camera()
                if cap is None:
                    time.sleep(1.0)
                    continue
                time.sleep(0.1)
                continue
            ret, frame = cap.read()
        if not ret:
            with cap_lock:
                if cap is not None:
                    cap.release()
            time.sleep(0.2)
            continue
        with frame_lock:
            latest_frame = frame
        time.sleep(0.001)


capture_thread: threading.Thread | None = None


def _start_capture_thread() -> None:
    global capture_thread
    if capture_thread is not None and capture_thread.is_alive():
        return
    stop_event.clear()
    capture_thread = threading.Thread(target=_capture_loop, daemon=True)
    capture_thread.start()


def frame_generator() -> Generator[bytes, None, None]:
    while True:
        try:
            with frame_lock:
                frame = None if latest_frame is None else latest_frame.copy()
            if frame is None:
                time.sleep(0.05)
                continue

            with process_lock:
                processed = process_frame(frame)
            ok, buffer = cv2.imencode('.jpg', processed)
            if not ok:
                continue

            frame_bytes = buffer.tobytes()
            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n'
            )
            time.sleep(0.01)
        except Exception:
            time.sleep(0.05)
            continue


@app.get('/video_feed')
def video_feed() -> StreamingResponse:
    headers = {
        'Cache-Control': 'no-cache, no-store, must-revalidate',
        'Pragma': 'no-cache',
        'Connection': 'keep-alive',
    }
    return StreamingResponse(
        frame_generator(),
        media_type='multipart/x-mixed-replace; boundary=frame',
        headers=headers,
    )


@app.post('/test/image')
async def test_image(file: UploadFile = File(...)) -> JSONResponse:
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image")
    
    with process_lock:
        processed = process_frame(frame, bypass_warmup=True)
    with state_lock:
        return JSONResponse(latest_status)

@app.post('/test/video')
async def test_video(file: UploadFile = File(...)) -> JSONResponse:
    # This is a simplified version; real video processing might need a separate thread
    # For now, we process the first frame to demonstrate the pipeline
    contents = await file.read()
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(contents)
            temp_path = tmp.name

        vid = cv2.VideoCapture(temp_path)
        ret, frame = vid.read()
        vid.release()
    finally:
        if temp_path:
            try:
                Path(temp_path).unlink(missing_ok=True)
            except Exception:
                pass
    
    if not ret:
        raise HTTPException(status_code=400, detail="Invalid video")
    
    with process_lock:
        process_frame(frame, bypass_warmup=True)
    with state_lock:
        return JSONResponse(latest_status)
@app.get('/status')
def status() -> JSONResponse:
    with state_lock:
        # Returning continuous values as requested
        payload = {
            'status': latest_status['status'],
            'final_score': latest_status['final_score'],
            'liveness_percent': latest_status['liveness_percent'],
            'motion_naturalness': latest_status['motion_naturalness'],
            'screen_rejection': latest_status['screen_rejection'],
            'skin_similarity': latest_status['skin_similarity'],
            'hand_presence': latest_status['hand_presence'],
            'hand_occlusion': latest_status['hand_occlusion'],
        }
    return JSONResponse(payload)


def _frontend_available() -> bool:
    return frontend_index.exists()


@app.get('/')
def frontend_root():
    if _frontend_available():
        return FileResponse(frontend_index)
    return PlainTextResponse('Frontend not built. Run: npm run build', status_code=404)


@app.get('/{full_path:path}')
def frontend_spa(full_path: str):
    if not _frontend_available():
        raise HTTPException(status_code=404, detail='Frontend not built')
    candidate = frontend_dist / full_path
    if candidate.is_file():
        return FileResponse(candidate)
    return FileResponse(frontend_index)


@app.on_event('startup')
def startup_event() -> None:
    _start_capture_thread()


@app.on_event('shutdown')
def shutdown_event() -> None:
    stop_event.set()
    with cap_lock:
        if cap is not None:
            cap.release()
    if capture_thread is not None:
        capture_thread.join(timeout=1.0)

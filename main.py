import time

import cv2
import numpy as np

from face_tracker import FaceTracker
from rppg_signal import RPPGBuffer, extract_green_mean
from signal_processing import bandpass_filter, compute_fft, estimate_bpm
from decision_model import DecisionModel
from visualization import Visualizer


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError('Could not open webcam.')

    face_tracker = FaceTracker()
    rppg_buffer = RPPGBuffer(max_seconds=10.0)
    decision_model = DecisionModel(min_samples=150)
    vis = Visualizer()

    prev_time = time.time()
    fps = 30.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        landmarks, roi = face_tracker.detect(frame)
        if roi is not None:
            mask = face_tracker.build_roi_mask(frame.shape, roi)
            green_mean = extract_green_mean(frame, mask)
            rppg_buffer.add_value(green_mean)
            frame = vis.draw_rois(frame, roi)
        else:
            mask = None

        ts, raw_signal = rppg_buffer.get_series()
        if raw_signal.size > 3:
            # Estimate fps
            now = time.time()
            dt = now - prev_time
            prev_time = now
            if dt > 1e-3:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            filt = bandpass_filter(raw_signal - np.mean(raw_signal), fs=fps)
            freqs, spectrum = compute_fft(filt, fs=fps)
            bpm, peak_power = estimate_bpm(freqs, spectrum)
            decision = decision_model.decide(filt, freqs, spectrum, bpm, peak_power)
        else:
            bpm, peak_power = 0.0, 0.0
            decision = decision_model.decide(raw_signal, np.array([]), np.array([]), bpm, peak_power)

        # Compose display
        status_color = (0, 255, 0) if decision.status == 'Verified Human' else (0, 0, 255)
        vis.overlay_text(frame, f'Status: {decision.status}', (20, 30), status_color)
        vis.overlay_text(frame, f'BPM: {bpm:.1f}', (20, 60), (255, 255, 255))

        waveform = vis.render_waveform(ts, raw_signal)
        # Put waveform at bottom-left
        h, w = frame.shape[:2]
        wh, ww = waveform.shape[:2]
        y1 = h - wh
        x1 = 0
        if y1 >= 0:
            frame[y1:h, x1:x1 + ww] = waveform

        cv2.imshow('TrustVerify', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()

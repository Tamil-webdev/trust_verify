from typing import Tuple

import cv2
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


class Visualizer:
    def __init__(self, plot_width: int = 640, plot_height: int = 240):
        self.plot_width = plot_width
        self.plot_height = plot_height
        self._fig, self._ax = plt.subplots(figsize=(6.4, 2.4), dpi=100)
        self._ax.set_facecolor('#0b0b0b')
        self._line, = self._ax.plot([], [], color='#00ff88', linewidth=2)
        self._ax.set_xlim(0, 10)
        self._ax.set_ylim(-1, 1)
        self._ax.set_title('rPPG Signal', color='white')
        self._ax.tick_params(colors='white')
        for spine in self._ax.spines.values():
            spine.set_color('white')

    def draw_rois(self, frame: np.ndarray, roi) -> np.ndarray:
        out = frame.copy()
        for (x1, y1, x2, y2) in [roi.forehead, roi.left_cheek, roi.right_cheek]:
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        fx1, fy1, fx2, fy2 = roi.face_bbox
        cv2.rectangle(out, (fx1, fy1), (fx2, fy2), (255, 255, 0), 1)
        return out

    def render_waveform(self, ts: np.ndarray, signal: np.ndarray) -> np.ndarray:
        if ts.size == 0:
            blank = np.zeros((self.plot_height, self.plot_width, 3), dtype=np.uint8)
            return blank
        sig = signal.copy()
        sig = sig - np.mean(sig)
        if np.std(sig) > 1e-6:
            sig = sig / np.std(sig)

        self._line.set_data(ts, sig)
        self._ax.set_xlim(max(0, ts[-1] - 10), ts[-1])
        self._ax.set_ylim(-3, 3)
        self._fig.canvas.draw()
        img = np.frombuffer(self._fig.canvas.tostring_rgb(), dtype=np.uint8)
        img = img.reshape(self._fig.canvas.get_width_height()[::-1] + (3,))
        img = cv2.resize(img, (self.plot_width, self.plot_height))
        return img

    @staticmethod
    def overlay_text(frame: np.ndarray, text: str, position: Tuple[int, int], color=(0, 255, 0)) -> None:
        cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

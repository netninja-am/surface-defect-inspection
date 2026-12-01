"""Local webcam capture with a newest-frame buffer."""
import os
import threading
import time

import cv2


class LatestCamera:
    """Drain the camera continuously, retaining only its newest frame."""
    def __init__(self, index=0):
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest = None
        self._error = None
        self._heartbeat = time.monotonic()
        self.capture = cv2.VideoCapture(index, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError("Cannot open webcam. Close other camera apps or try another camera index.")
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self):
        sequence = 0
        try:
            while not self._stop.is_set():
                if time.monotonic() - self._heartbeat > 60:
                    raise RuntimeError("Camera stopped after 60 seconds without an active preview. Press Stop, then Start.")
                ok, frame = self.capture.read()
                if not ok or frame is None:
                    raise RuntimeError("Webcam stopped supplying frames. Press Stop, then Start.")
                sequence += 1
                with self._lock:
                    self._latest = (sequence, time.monotonic(), frame)
        except Exception as error:
            with self._lock:
                self._error = str(error)
        finally:
            self.capture.release()

    def latest(self):
        self._heartbeat = time.monotonic()
        with self._lock:
            if self._error:
                raise RuntimeError(self._error)
            if self._latest is None:
                return None
            sequence, captured, frame = self._latest
            if time.monotonic() - captured > 5:
                raise RuntimeError("Camera frame is stale. Press Stop, then Start.")
            return sequence, captured, frame.copy()

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1)
        if self._thread.is_alive():
            self.capture.release()



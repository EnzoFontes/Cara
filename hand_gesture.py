"""
hand_gesture.py
Detects hand gestures using MediaPipe HandLandmarker (up to 2 hands).

Returned gestures:
  "one"   – only index finger pointing up, thumb down (single hand)
  "l"     – index up + thumb out sideways, others down (single hand)
  "four"  – index, middle, ring, pinky up; thumb down (single hand)
  "six"   – 6 total fingers extended across both hands
  "seven" – 7 total fingers extended across both hands
  "ten"   – all 10 fingers extended across both hands
"""

import os
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

_HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def _ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Baixando modelo de maos (~25 MB, apenas na primeira vez)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Modelo baixado.")


def _count_fingers(landmarks):
    """Count extended fingers for a single hand's landmarks."""
    count = 0
    # Thumb: tip further from palm center than IP joint (horizontal extension)
    if abs(landmarks[4].x - landmarks[2].x) > 0.04:
        count += 1
    # Index, middle, ring, pinky: tip above PIP (lower y value)
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        if landmarks[tip].y < landmarks[pip].y:
            count += 1
    return count


def _is_one_gesture(landmarks):
    index_up  = landmarks[8].y  < landmarks[6].y
    middle_dn = landmarks[12].y > landmarks[10].y
    ring_dn   = landmarks[16].y > landmarks[14].y
    pinky_dn  = landmarks[20].y > landmarks[18].y
    thumb_dn  = abs(landmarks[4].x - landmarks[2].x) <= 0.04
    return index_up and middle_dn and ring_dn and pinky_dn and thumb_dn


def _is_l_gesture(landmarks):
    index_up  = landmarks[8].y  < landmarks[6].y
    middle_dn = landmarks[12].y > landmarks[10].y
    ring_dn   = landmarks[16].y > landmarks[14].y
    pinky_dn  = landmarks[20].y > landmarks[18].y
    thumb_out = abs(landmarks[4].x - landmarks[2].x) > 0.04
    return index_up and middle_dn and ring_dn and pinky_dn and thumb_out


def _is_four_gesture(landmarks):
    index_up  = landmarks[8].y  < landmarks[6].y
    middle_up = landmarks[12].y < landmarks[10].y
    ring_up   = landmarks[16].y < landmarks[14].y
    pinky_up  = landmarks[20].y < landmarks[18].y
    thumb_dn  = abs(landmarks[4].x - landmarks[2].x) <= 0.04
    return index_up and middle_up and ring_up and pinky_up and thumb_dn


def _draw_hand(frame, landmarks, w, h):
    for a, b in _HAND_CONNECTIONS:
        x1 = int(landmarks[a].x * w)
        y1 = int(landmarks[a].y * h)
        x2 = int(landmarks[b].x * w)
        y2 = int(landmarks[b].y * h)
        cv2.line(frame, (x1, y1), (x2, y2), (255, 180, 0), 2)
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (cx, cy), 4, (0, 220, 255), -1)


class HandGestureDetector:
    def __init__(self):
        _ensure_model()
        options = HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = HandLandmarker.create_from_options(options)

    def process(self, frame_bgr):
        """
        Returns:
            gesture (str | None): "one", "six", "seven", or None
            annotated_frame: frame with hand skeleton(s) drawn
            total_fingers (int): total extended fingers across all hands
        """
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        annotated = frame_bgr.copy()

        if not result.hand_landmarks:
            return None, annotated, 0

        total_fingers = 0
        for hand_lms in result.hand_landmarks:
            _draw_hand(annotated, hand_lms, w, h)
            total_fingers += _count_fingers(hand_lms)

        # Determine gesture
        if total_fingers == 10:
            gesture = "ten"
        elif len(result.hand_landmarks) == 1 and _is_l_gesture(result.hand_landmarks[0]):
            gesture = "l"
        elif len(result.hand_landmarks) == 1 and _is_one_gesture(result.hand_landmarks[0]):
            gesture = "one"
        elif len(result.hand_landmarks) == 1 and _is_four_gesture(result.hand_landmarks[0]):
            gesture = "four"
        elif total_fingers == 6:
            gesture = "six"
        elif total_fingers == 7:
            gesture = "seven"
        else:
            gesture = None

        return gesture, annotated, total_fingers

    def close(self):
        self._landmarker.close()

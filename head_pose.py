"""
head_pose.py
Calculates head pitch (up/down tilt) using the MediaPipe Tasks FaceLandmarker API.

Positive pitch  → head tilted downward (looking at phone/desk)
Negative pitch  → head tilted upward
Zero            → head level

First run will download the face landmarker model (~29 MB) automatically.
"""

import os
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    RunningMode,
)

# -----------------------------------------------------------------------
# Model download
# -----------------------------------------------------------------------
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "face_landmarker.task")


def _ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading face landmarker model (~29 MB, first run only)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded.")


# -----------------------------------------------------------------------
# 3D face model points for solvePnP  (mm, face-centred coords)
# Landmark indices: nose tip=1, chin=152, L-eye=33, R-eye=263, L-mouth=61, R-mouth=291
# -----------------------------------------------------------------------
_MODEL_POINTS = np.array([
    (0.0,      0.0,     0.0),
    (0.0,    -63.6,   -12.5),
    (-43.3,   32.7,   -26.0),
    (43.3,    32.7,   -26.0),
    (-28.9,  -28.9,   -24.1),
    (28.9,   -28.9,   -24.1),
], dtype=np.float64)

_LANDMARK_IDS = [1, 152, 33, 263, 61, 291]

# A sparse set of connections to draw (edges between landmark pairs)
# Taken from the standard FaceMesh oval + key contour points
_DRAW_CONNECTIONS = [
    (10, 338), (338, 297), (297, 332), (332, 284), (284, 251),
    (251, 389), (389, 356), (356, 454), (454, 323), (323, 361),
    (361, 288), (288, 397), (397, 365), (365, 379), (379, 378),
    (378, 400), (400, 377), (377, 152), (152, 148), (148, 176),
    (176, 149), (149, 150), (150, 136), (136, 172), (172, 58),
    (58, 132), (132, 93), (93, 234), (234, 127), (127, 162),
    (162, 21), (21, 54), (54, 103), (103, 67), (67, 109), (109, 10),
    # Eyes
    (33, 7), (7, 163), (163, 144), (144, 145), (145, 153),
    (153, 154), (154, 155), (155, 133), (133, 173), (173, 157),
    (157, 158), (158, 159), (159, 160), (160, 161), (161, 246), (246, 33),
    (263, 249), (249, 390), (390, 373), (373, 374), (374, 380),
    (380, 381), (381, 382), (382, 362), (362, 398), (398, 384),
    (384, 385), (385, 386), (386, 387), (387, 388), (388, 466), (466, 263),
    # Lips
    (61, 185), (185, 40), (40, 39), (39, 37), (37, 0), (0, 267),
    (267, 269), (269, 270), (270, 409), (409, 291),
    (61, 146), (146, 91), (91, 181), (181, 84), (84, 17), (17, 314),
    (314, 405), (405, 321), (321, 375), (375, 291),
    # Nose bridge
    (168, 6), (6, 197), (197, 195), (195, 5),
]


class HeadPoseEstimator:
    def __init__(self):
        _ensure_model()
        options = FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)

    def process(self, frame_bgr):
        """
        Args:
            frame_bgr: OpenCV BGR frame (numpy array)

        Returns:
            pitch (float | None): head pitch in degrees; None if no face detected
            annotated_frame: BGR frame with landmarks drawn
            result: raw MediaPipe FaceLandmarkerResult
        """
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = self._landmarker.detect(mp_image)
        annotated = frame_bgr.copy()

        if not result.face_landmarks:
            cv2.putText(annotated, "No face detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return None, annotated, result

        landmarks = result.face_landmarks[0]

        # Draw connections
        for (a, b) in _DRAW_CONNECTIONS:
            if a < len(landmarks) and b < len(landmarks):
                x1, y1 = int(landmarks[a].x * w), int(landmarks[a].y * h)
                x2, y2 = int(landmarks[b].x * w), int(landmarks[b].y * h)
                cv2.line(annotated, (x1, y1), (x2, y2), (0, 200, 0), 1)

        # Draw key landmarks as larger dots
        for idx in _LANDMARK_IDS:
            x, y = int(landmarks[idx].x * w), int(landmarks[idx].y * h)
            cv2.circle(annotated, (x, y), 4, (0, 255, 255), -1)

        # solvePnP: extract 2D positions of the 6 key landmarks
        image_points = np.array([
            (landmarks[idx].x * w, landmarks[idx].y * h)
            for idx in _LANDMARK_IDS
        ], dtype=np.float64)

        focal_length = w
        camera_matrix = np.array([
            [focal_length, 0,      w / 2],
            [0,      focal_length, h / 2],
            [0,      0,            1    ],
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1))

        success, rotation_vec, _ = cv2.solvePnP(
            _MODEL_POINTS,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return None, annotated, result

        rotation_mat, _ = cv2.Rodrigues(rotation_vec)
        pose_mat = cv2.hconcat([rotation_mat, np.zeros((3, 1))])
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)

        pitch = -float(euler_angles[0][0])  # negated: positivo = olhando para baixo

        color = (0, 0, 255) if pitch > 0 else (0, 255, 0)
        cv2.putText(annotated, f"Pitch: {pitch:.1f}deg", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        return pitch, annotated, result

    def close(self):
        self._landmarker.close()

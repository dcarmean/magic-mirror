import cv2
import numpy as np
import mediapipe as mp


class FaceDetector:
    """MediaPipe Face Mesh: 468 3D landmarks per face (+ 10 iris with refine)."""

    # Key landmark indices
    LEFT_IRIS = [468, 469, 470, 471, 472]
    RIGHT_IRIS = [473, 474, 475, 476, 477]
    LEFT_EYE_INNER = 133
    LEFT_EYE_OUTER = 33
    RIGHT_EYE_INNER = 362
    RIGHT_EYE_OUTER = 263
    FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

    def __init__(self, max_faces=1, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=max_faces,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def detect(self, frame):
        """Detect faces and return list of FaceResult objects."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        if not results.multi_face_landmarks:
            return []

        h, w = frame.shape[:2]
        faces = []
        for face_landmarks in results.multi_face_landmarks:
            landmarks = np.array(
                [(lm.x * w, lm.y * h, lm.z * w) for lm in face_landmarks.landmark],
                dtype=np.float32
            )
            faces.append(FaceResult(landmarks, w, h))
        return faces


class FaceResult:
    """Parsed face detection result with landmarks and derived geometry."""

    def __init__(self, landmarks, frame_w, frame_h):
        self.landmarks = landmarks  # (478, 3) array
        self.frame_w = frame_w
        self.frame_h = frame_h

        # Bounding box from face oval
        oval_pts = landmarks[FaceDetector.FACE_OVAL, :2].astype(int)
        x, y, w, h = cv2.boundingRect(oval_pts)
        pad = int(max(w, h) * 0.15)
        self.bbox = (
            max(0, x - pad), max(0, y - pad),
            min(frame_w, x + w + pad), min(frame_h, y + h + pad)
        )

        # Iris centers
        self.left_iris = landmarks[FaceDetector.LEFT_IRIS[0], :2]
        self.right_iris = landmarks[FaceDetector.RIGHT_IRIS[0], :2]

        # Eye corners
        self.left_eye_inner = landmarks[FaceDetector.LEFT_EYE_INNER, :2]
        self.left_eye_outer = landmarks[FaceDetector.LEFT_EYE_OUTER, :2]
        self.right_eye_inner = landmarks[FaceDetector.RIGHT_EYE_INNER, :2]
        self.right_eye_outer = landmarks[FaceDetector.RIGHT_EYE_OUTER, :2]

    def get_face_oval_mask(self):
        """Returns a binary mask of the face oval region."""
        mask = np.zeros((self.frame_h, self.frame_w), dtype=np.uint8)
        oval_pts = self.landmarks[FaceDetector.FACE_OVAL, :2].astype(np.int32)
        cv2.fillConvexPoly(mask, oval_pts, 255)
        return mask

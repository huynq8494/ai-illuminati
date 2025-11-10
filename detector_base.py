"""Base class for face detectors."""

from abc import ABC, abstractmethod
from typing import Tuple, List, Optional
import numpy as np
from PIL import Image
import cv2


class BaseFaceDetector(ABC):
    """Abstract base class for face detection models."""

    def __init__(self):
        self.device = 'cpu'
        self.crop_size = (112, 112)

    def set_device(self, device: str):
        """
        Set the device for face detection.

        Args:
            device: Target device ('cpu' or 'cuda')
        """
        self.device = device if device in ['cpu', 'cuda'] else 'cpu'

    @abstractmethod
    def detect_faces(self, frame: np.ndarray) -> Tuple[Optional[List], Optional[List]]:
        """
        Detect faces in a frame.

        Args:
            frame: Input image as numpy array (BGR format)

        Returns:
            Tuple of (bboxes, faces) where:
                - bboxes: List of [x1, y1, x2, y2, confidence]
                - faces: List of cropped and aligned face images
        """
        pass

    def preprocess_frame(self, frame: np.ndarray) -> Image.Image:
        """Convert BGR frame to RGB PIL Image."""
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    def crop_face(self, frame: np.ndarray, bbox: List[float]) -> Image.Image:
        """Crop and resize face from frame based on bounding box."""
        x1, y1, x2, y2 = [int(coord) for coord in bbox[:4]]
        face_crop = frame[y1:y2, x1:x2]
        if face_crop.size > 0:
            face_crop = cv2.resize(face_crop, self.crop_size)
            return Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
        return None


class FaceAligner:
    """Handle face alignment and cropping operations."""

    def __init__(self, crop_size: Tuple[int, int] = (112, 112)):
        self.crop_size = crop_size
        self.reference_pts = self._init_reference_points()

    def _init_reference_points(self) -> np.ndarray:
        """Initialize standard reference facial points for 112x112 face."""
        pts = np.array([
            [38.2946, 51.6963],  # left eye
            [73.5318, 51.5014],  # right eye
            [56.0252, 71.7366],  # nose tip
            [41.5493, 92.3655],  # left mouth corner
            [70.7299, 92.2041]   # right mouth corner
        ], dtype=np.float32)
        pts.flags.writeable = False
        return pts

    def align_face(self, image: np.ndarray, landmarks: np.ndarray,
                  method: str = 'similarity') -> Optional[np.ndarray]:
        """
        Align face using facial landmarks.

        Args:
            image: Input image
            landmarks: Facial landmarks, shape (5, 2)
            method: 'similarity' or 'affine'

        Returns:
            Aligned face image or None if alignment fails
        """
        try:
            src_pts = np.array(landmarks, dtype=np.float32)
            if src_pts.shape != (5, 2):
                return None

            if method == 'affine':
                M = cv2.getAffineTransform(src_pts[:3], self.reference_pts[:3])
            else:  # similarity
                M = self._estimate_similarity_transform(src_pts, self.reference_pts)

            aligned = cv2.warpAffine(
                image, M, self.crop_size,
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(128, 128, 128)
            )
            return aligned

        except Exception:
            return None

    def _estimate_similarity_transform(self, src_pts: np.ndarray,
                                      dst_pts: np.ndarray) -> np.ndarray:
        """Estimate similarity transformation matrix."""
        num_pts = src_pts.shape[0]

        # Center points
        src_mean = np.mean(src_pts, axis=0)
        dst_mean = np.mean(dst_pts, axis=0)

        src_centered = src_pts - src_mean
        dst_centered = dst_pts - dst_mean

        # Compute scale
        src_scale = np.sqrt(np.sum(src_centered ** 2) / num_pts)
        dst_scale = np.sqrt(np.sum(dst_centered ** 2) / num_pts)

        # Normalize
        src_normalized = src_centered / src_scale
        dst_normalized = dst_centered / dst_scale

        # Compute rotation using SVD
        H = src_normalized.T @ dst_normalized
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T

        # Ensure proper rotation
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        # Build transformation matrix
        scale = dst_scale / src_scale
        translation = dst_mean - scale * R @ src_mean

        M = np.zeros((2, 3), dtype=np.float32)
        M[:, :2] = scale * R
        M[:, 2] = translation

        return M

    def crop_with_padding(self, image: np.ndarray, bbox: List[float]) -> Optional[np.ndarray]:
        """Crop face with padding to maintain aspect ratio."""
        try:
            x1, y1, x2, y2 = map(int, bbox[:4])

            # Make square with padding
            width = x2 - x1
            height = y2 - y1
            size = max(width, height)

            pad_x = (size - width) // 2
            pad_y = (size - height) // 2

            # Apply padding with bounds checking
            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(image.shape[1], x1 + size)
            y2 = min(image.shape[0], y1 + size)

            face = image[y1:y2, x1:x2]

            if face.shape[0] > 0 and face.shape[1] > 0:
                return cv2.resize(face, self.crop_size, interpolation=cv2.INTER_LINEAR)

            return None

        except Exception:
            return None

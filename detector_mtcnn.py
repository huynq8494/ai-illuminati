from typing import Tuple, List, Optional
import numpy as np
from PIL import Image
import cv2
from face_alignment import mtcnn

from detector_base import BaseFaceDetector


class MTCNNDetector(BaseFaceDetector):
    def __init__(self):
        super().__init__()
        self.model = mtcnn.MTCNN(device=self.device, crop_size=self.crop_size)

    def detect_faces(self, frame: np.ndarray) -> Tuple[Optional[List], Optional[List]]:
        try:
            rgb_image = self.preprocess_frame(frame)
            bboxes, faces = self.model.align_multi(rgb_image)
            return bboxes, faces
        except Exception as e:
            print(f"Error in MTCNN detection: {str(e)}")
            return None, None

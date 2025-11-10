from typing import Tuple, List, Optional, Dict, Any
from dataclasses import dataclass
import numpy as np
from PIL import Image
import cv2
import os
import onnxruntime

from detector_base import BaseFaceDetector, FaceAligner


@dataclass
class SCRFDConfig:
    """Configuration for SCRFD detector."""
    input_size: Tuple[int, int] = (640, 640)
    nms_threshold: float = 0.4
    threshold: float = 0.7
    crop_size: Tuple[int, int] = (112, 112)
    device: str = 'cpu'
    max_cache_size: int = 100

    @property
    def providers(self) -> List[str]:
        """Get ONNX Runtime providers based on device."""
        if self.device == 'cuda':
            return ['CUDAExecutionProvider', 'CPUExecutionProvider']
        return ['CPUExecutionProvider']


@dataclass
class ModelOutputConfig:
    """Model output configuration parsed from ONNX model."""
    fmc: int
    feat_stride_fpn: List[int]
    num_anchors: int
    use_kps: bool
    batched: bool
    input_name: str
    output_names: List[str]

class SCRFDDetector(BaseFaceDetector):
    """SCRFD Face Detector with improved OOP design."""

    def __init__(self, model_path: str, config: Optional[SCRFDConfig] = None):
        """
        Initialize SCRFD detector.

        Args:
            model_path: Path to ONNX model file
            config: Optional configuration object
        """
        super().__init__()
        self.config = config or SCRFDConfig()
        self.crop_size = self.config.crop_size

        # Initialize components
        self._model = ModelInference(model_path, self.config)
        self._face_aligner = FaceAligner(self.config.crop_size)
        self._threshold = self.config.threshold

    def set_threshold(self, threshold: float) -> None:
        """
        Set detection confidence threshold.

        Args:
            threshold: Confidence threshold between 0 and 1
        """
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1")
        self._threshold = threshold

    def detect_faces(self, frame: np.ndarray) -> Tuple[Optional[List], Optional[List[Image.Image]]]:
        """
        Detect faces in a frame.

        Args:
            frame: Input image as numpy array (BGR format)

        Returns:
            Tuple of (bboxes, faces) where:
                - bboxes: List of [x1, y1, x2, y2, confidence]
                - faces: List of cropped and aligned face images as PIL Images
        """
        try:
            # Run detection
            detections, keypoints = self._model.forward(frame, self._threshold)

            if detections is None or len(detections) == 0:
                return None, None

            # Convert detections to list format
            bboxes = detections.tolist()

            # Extract and align faces
            # TODO: Remove this
            for i, det in enumerate(detections):
                x1, y1, x2, y2 = det[:4].astype(int)
                # Ensure coordinates are within image bounds
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame.shape[1], x2)
                y2 = min(frame.shape[0], y2)

                # Crop face from frame
                face_crop = frame[y1:y2, x1:x2]
                if face_crop.size > 0:
                    cv2.imwrite(f'before_align_{i}.jpg', face_crop)

            faces = self._extract_faces(frame, detections, keypoints)

            # TODO: Remove this
            if faces:
                for i, face in enumerate(faces):
                    face_bgr = cv2.cvtColor(np.array(face), cv2.COLOR_RGB2BGR)
                    cv2.imwrite(f'after_align_{i}.jpg', face_bgr)

            return bboxes, faces if faces else None

        except Exception as e:
            print(f"Error in SCRFD detection: {str(e)}")
            return None, None

    def _extract_faces(self, image: np.ndarray, detections: np.ndarray,
                      keypoints: Optional[np.ndarray]) -> List[Image.Image]:
        """Extract and align face crops from detections."""
        faces = []

        for i, det in enumerate(detections):
            face = None

            # Try alignment with keypoints first
            if keypoints is not None and i < len(keypoints):
                face = self._face_aligner.align_face(
                    image, keypoints[i], method='similarity'
                )

            # Fallback to simple crop
            if face is None:
                face = self._face_aligner.crop_with_padding(image, det)

            # Convert to PIL Image
            if face is not None:
                face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                faces.append(Image.fromarray(face_rgb))

        return faces

class AnchorGenerator:
    """Generate and cache anchor centers for feature maps."""

    def __init__(self, max_cache_size: int = 100):
        self.max_cache_size = max_cache_size
        self._cache: Dict[Tuple[int, int, int], np.ndarray] = {}

    def generate_anchors(self, height: int, width: int, stride: int,
                        num_anchors: int = 1) -> np.ndarray:
        """
        Generate anchor centers for given feature map dimensions.

        Args:
            height: Feature map height
            width: Feature map width
            stride: Feature stride
            num_anchors: Number of anchors per location

        Returns:
            Anchor centers array of shape (K*num_anchors, 2)
        """
        key = (height, width, stride)

        if key in self._cache:
            return self._cache[key]

        # Generate grid of anchor centers
        anchor_centers = np.stack(
            np.mgrid[:height, :width][::-1],
            axis=-1
        ).astype(np.float32)

        # Scale by stride
        anchor_centers = (anchor_centers * stride).reshape((-1, 2))

        # Duplicate for multiple anchors if needed
        if num_anchors > 1:
            anchor_centers = np.stack(
                [anchor_centers] * num_anchors,
                axis=1
            ).reshape((-1, 2))

        # Cache if not full
        if len(self._cache) < self.max_cache_size:
            self._cache[key] = anchor_centers

        return anchor_centers

class PostProcessor:
    """Handle post-processing of model outputs."""

    def __init__(self, nms_threshold: float = 0.4):
        self.nms_threshold = nms_threshold

    def apply_nms(self, detections: np.ndarray) -> List[int]:
        """
        Apply Non-Maximum Suppression.

        Args:
            detections: Array of [x1, y1, x2, y2, score]

        Returns:
            Indices of detections to keep
        """
        if len(detections) == 0:
            return []

        x1 = detections[:, 0]
        y1 = detections[:, 1]
        x2 = detections[:, 2]
        y2 = detections[:, 3]
        scores = detections[:, 4]

        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)

            inds = np.where(ovr <= self.nms_threshold)[0]
            order = order[inds + 1]

        return keep

    def distance2bbox(self, points: np.ndarray, distance: np.ndarray) -> np.ndarray:
        """Convert distance predictions to bounding boxes."""
        x1 = points[:, 0] - distance[:, 0]
        y1 = points[:, 1] - distance[:, 1]
        x2 = points[:, 0] + distance[:, 2]
        y2 = points[:, 1] + distance[:, 3]
        return np.stack([x1, y1, x2, y2], axis=-1)

    def distance2kps(self, points: np.ndarray, distance: np.ndarray) -> np.ndarray:
        """Convert distance predictions to keypoints."""
        preds = []
        for i in range(0, distance.shape[1], 2):
            px = points[:, i % 2] + distance[:, i]
            py = points[:, i % 2 + 1] + distance[:, i + 1]
            preds.append(px)
            preds.append(py)
        return np.stack(preds, axis=-1)

class ModelInference:
    """Handle ONNX model loading and inference."""

    def __init__(self, model_path: str, config: SCRFDConfig):
        self.config = config
        self.session = self._load_model(model_path)
        self.model_config = self._parse_model_config()
        self.anchor_generator = AnchorGenerator(config.max_cache_size)
        self.post_processor = PostProcessor(config.nms_threshold)

    def _load_model(self, model_path: str) -> onnxruntime.InferenceSession:
        """Load ONNX model."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"SCRFD model not found: {model_path}")

        return onnxruntime.InferenceSession(
            model_path,
            providers=self.config.providers
        )

    def _parse_model_config(self) -> ModelOutputConfig:
        """Parse model configuration from ONNX outputs."""
        input_cfg = self.session.get_inputs()[0]
        input_shape = input_cfg.shape
        outputs = self.session.get_outputs()

        # Determine if model supports batching
        batched = len(outputs[0].shape) == 3

        # Parse model architecture from output count
        num_outputs = len(outputs)
        if num_outputs == 6:
            fmc, stride_fpn, num_anchors, use_kps = 3, [8, 16, 32], 2, False
        elif num_outputs == 9:
            fmc, stride_fpn, num_anchors, use_kps = 3, [8, 16, 32], 2, True
        elif num_outputs == 10:
            fmc, stride_fpn, num_anchors, use_kps = 5, [8, 16, 32, 64, 128], 1, False
        elif num_outputs == 15:
            fmc, stride_fpn, num_anchors, use_kps = 5, [8, 16, 32, 64, 128], 1, True
        else:
            raise ValueError(f"Unsupported model with {num_outputs} outputs")

        return ModelOutputConfig(
            fmc=fmc,
            feat_stride_fpn=stride_fpn,
            num_anchors=num_anchors,
            use_kps=use_kps,
            batched=batched,
            input_name=input_cfg.name,
            output_names=[o.name for o in outputs]
        )

    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Preprocess image for model input.

        Returns:
            Tuple of (preprocessed_image, scale_factor)
        """
        input_size = self.config.input_size
        im_ratio = float(image.shape[0]) / image.shape[1]
        model_ratio = float(input_size[1]) / input_size[0]

        if im_ratio > model_ratio:
            new_height = input_size[1]
            new_width = int(new_height / im_ratio)
        else:
            new_width = input_size[0]
            new_height = int(new_width * im_ratio)

        det_scale = float(new_height) / image.shape[0]
        resized = cv2.resize(image, (new_width, new_height))

        # Pad to model input size
        det_img = np.zeros((input_size[1], input_size[0], 3), dtype=np.uint8)
        det_img[:new_height, :new_width, :] = resized

        return det_img, det_scale

    def forward(self, image: np.ndarray, threshold: float) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Run model inference and decode outputs.

        Returns:
            Tuple of (detections, keypoints)
        """
        # Preprocess
        det_img, det_scale = self.preprocess(image)

        # Create blob
        blob = cv2.dnn.blobFromImage(
            det_img, 1.0/128,
            tuple(det_img.shape[0:2][::-1]),
            (127.5, 127.5, 127.5),
            swapRB=True
        )

        # Run inference
        outputs = self.session.run(
            self.model_config.output_names,
            {self.model_config.input_name: blob}
        )

        # Decode outputs
        detections, keypoints = self._decode_outputs(
            outputs, blob.shape[2:], threshold
        )

        # Scale back to original image
        if detections is not None:
            detections[:, :4] /= det_scale
            if keypoints is not None:
                keypoints /= det_scale

        return detections, keypoints

    def _decode_outputs(self, outputs: List[np.ndarray],
                       input_shape: Tuple[int, int],
                       threshold: float) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Decode model outputs to detections and keypoints."""
        scores_list = []
        bboxes_list = []
        kpss_list = []

        input_height, input_width = input_shape
        cfg = self.model_config

        for idx, stride in enumerate(cfg.feat_stride_fpn):
            # Extract outputs
            if cfg.batched:
                scores = outputs[idx][0]
                bbox_preds = outputs[idx + cfg.fmc][0] * stride
                if cfg.use_kps:
                    kps_preds = outputs[idx + cfg.fmc * 2][0] * stride
            else:
                scores = outputs[idx]
                bbox_preds = outputs[idx + cfg.fmc] * stride
                if cfg.use_kps:
                    kps_preds = outputs[idx + cfg.fmc * 2] * stride

            # Generate anchors
            height = input_height // stride
            width = input_width // stride
            anchors = self.anchor_generator.generate_anchors(
                height, width, stride, cfg.num_anchors
            )

            # Filter by threshold
            pos_inds = np.where(scores >= threshold)[0]
            if len(pos_inds) == 0:
                continue

            # Decode boxes
            bboxes = self.post_processor.distance2bbox(anchors, bbox_preds)
            pos_scores = scores[pos_inds]
            pos_bboxes = bboxes[pos_inds]

            scores_list.append(pos_scores)
            bboxes_list.append(pos_bboxes)

            # Decode keypoints if available
            if cfg.use_kps:
                kpss = self.post_processor.distance2kps(anchors, kps_preds)
                kpss = kpss.reshape((kpss.shape[0], -1, 2))
                pos_kpss = kpss[pos_inds]
                kpss_list.append(pos_kpss)

        if not scores_list:
            return None, None

        # Combine all detections
        scores = np.vstack(scores_list)
        bboxes = np.vstack(bboxes_list)

        # Sort by score
        order = scores.ravel().argsort()[::-1]

        # Create detection array
        detections = np.hstack((bboxes, scores)).astype(np.float32)
        detections = detections[order, :]

        # Apply NMS
        keep = self.post_processor.apply_nms(detections)
        detections = detections[keep, :]

        # Handle keypoints
        keypoints = None
        if cfg.use_kps and kpss_list:
            keypoints = np.vstack(kpss_list)
            keypoints = keypoints[order, :, :]
            keypoints = keypoints[keep, :, :]

        return detections, keypoints

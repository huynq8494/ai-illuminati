from abc import ABC, abstractmethod
from typing import Tuple, List, Optional
import torch
from torchvision import transforms
from face_alignment import align
from backbones import get_model

from PIL import Image
from face_alignment import mtcnn
import cv2
import os
import numpy as np
import argparse
from pathlib import Path
import onnxruntime

from detector_base import BaseFaceDetector
from detector_mtcnn import MTCNNDetector
from detector_scrfd import SCRFDDetector


class FaceDetectorFactory:
    """Factory class for creating face detector instances."""

    _detectors = {
        'mtcnn': MTCNNDetector,
        'scrfd': SCRFDDetector
    }

    @classmethod
    def create_detector(cls, detector_type: str, **kwargs) -> BaseFaceDetector:
        """
        Create a face detector instance.

        Args:
            detector_type: Type of detector ('mtcnn' or 'scrfd')
            **kwargs: Additional arguments for detector initialization

        Returns:
            Instance of face detector
        """
        if detector_type not in cls._detectors:
            raise ValueError(f"Unknown detector type: {detector_type}. "
                           f"Available: {list(cls._detectors.keys())}")

        detector_class = cls._detectors[detector_type]

        if detector_type == 'scrfd' and 'model_path' not in kwargs:
            raise ValueError("SCRFD detector requires 'model_path' parameter")

        return detector_class(**kwargs)

    @classmethod
    def register_detector(cls, name: str, detector_class: type):
        """Register a new detector type."""
        if not issubclass(detector_class, BaseFaceDetector):
            raise TypeError(f"{detector_class} must inherit from BaseFaceDetector")
        cls._detectors[name] = detector_class


class FaceDetection:
    """High-level face detection interface."""

    def __init__(self, detector_type: str = 'mtcnn', **detector_kwargs):
        """
        Initialize face detection with specified detector.

        Args:
            detector_type: Type of detector to use
            **detector_kwargs: Arguments passed to detector initialization
        """
        self.detector = FaceDetectorFactory.create_detector(detector_type, **detector_kwargs)
        self.detector_type = detector_type

    def detect_faces(self, frame: np.ndarray) -> Tuple[Optional[List], Optional[List]]:
        """Detect faces in a frame using the configured detector."""
        return self.detector.detect_faces(frame)

    def get_detector_info(self) -> dict:
        """Get information about the current detector."""
        return {
            'type': self.detector_type,
            'device': self.detector.device,
            'crop_size': self.detector.crop_size
        }

class FaceDetectionHelper:
    """Helper class for face detection visualization and processing."""

    def __init__(self, face_detection: FaceDetection):
        self.face_detection = face_detection
        self.supported_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}

    def visualize_detections(self, frame: np.ndarray, bboxes: List[List[float]]) -> None:
        """Draw bounding boxes on frame and display."""
        for x1, y1, x2, y2, confidence in bboxes:
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(frame, f'{confidence:.2f}', (int(x1), int(y1-10)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imshow(f"Face Detection - Press 'ESC' key to exit", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def save_detected_faces(self, faces: List[Image.Image], output_dir: str,
                           base_filename: str) -> int:
        """Save detected faces to output directory."""
        os.makedirs(output_dir, exist_ok=True)
        saved_count = 0

        for i, face in enumerate(faces):
            if face is not None:
                face_filename = f"{base_filename}_face_{i+1}.jpg"
                face_path = os.path.join(output_dir, face_filename)

                # if isinstance(face, torch.Tensor):
                #     face_np = face.permute(1, 2, 0).numpy()
                #     face_np = (face_np * 255).astype(np.uint8)
                #     face_pil = Image.fromarray(face_np)
                # elif isinstance(face, np.ndarray):
                #     if len(face.shape) == 3 and face.shape[2] == 3:
                #         face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                #         face_pil = Image.fromarray(face_rgb)
                #     else:
                #         face_pil = Image.fromarray(face)
                # else:
                #     face_pil = face
                face_pil = face

                face_pil.save(face_path)
                saved_count += 1

        if saved_count > 0:
            print(f"Saved {saved_count} faces to {output_dir}")
        return saved_count

    def process_single_image(self, image_path: str, output_dir: str,
                            visualize: bool = True) -> int:
        """Process a single image file."""
        print(f"Processing single image: {image_path}")
        frame = cv2.imread(image_path)

        if frame is None:
            print(f"Error: Could not read image {image_path}")
            return 0

        bboxes, faces = self.face_detection.detect_faces(frame)

        if bboxes is None or faces is None:
            print("No faces detected")
            return 0

        print(f"Found {len(faces)} faces")
        saved_count = self.save_detected_faces(faces, output_dir, Path(image_path).stem)

        if visualize:
            self.visualize_detections(frame, bboxes)

        return saved_count

    def process_directory(self, input_dir: str, output_dir: str) -> int:
        """Process all images in a directory."""
        input_path = Path(input_dir)
        image_files = [f for f in input_path.iterdir()
                      if f.suffix.lower() in self.supported_extensions]

        print(f"Processing {len(image_files)} images from {input_dir}")
        print(f"Output directory: {output_dir}")
        print(f"Using detector: {self.face_detection.get_detector_info()['type']}")

        total_faces = 0
        for image_file in image_files:
            frame = cv2.imread(str(image_file))
            if frame is None:
                print(f"Warning: Could not read {image_file}")
                continue

            bboxes, faces = self.face_detection.detect_faces(frame)

            if bboxes is not None and faces is not None and len(faces) > 0:
                print(f"{image_file.name}: Found {len(faces)} faces")
                saved_count = self.save_detected_faces(faces, output_dir, image_file.stem)
                total_faces += saved_count

        print(f"\nProcessing complete! Total faces detected and saved: {total_faces}")
        return total_faces

    def process_single_video(self, video_path: str, output_dir: str = "output_faces",
                         visualize: bool = False, save_frames: bool = False,
                         frame_skip: int = 1) -> int:
        """
        Process a video file for face detection.

        Args:
            video_path: Path to the video file
            output_dir: Directory to save detected faces
            visualize: Whether to show real-time detection visualization
            save_frames: Whether to save detected faces from frames
            frame_skip: Process every nth frame (1 = process all frames)

        Returns:
            Total number of faces detected and saved
        """
        print(f"Processing video: {video_path}")

        # Open video file
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return 0

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"Video properties: {width}x{height} @ {fps}fps, {total_frames} total frames")
        print(f"Processing every {frame_skip} frame(s)")
        print(f"Using detector: {self.face_detection.get_detector_info()['type']}")

        # Create output directory if saving faces
        if save_frames:
            os.makedirs(output_dir, exist_ok=True)

        video_name = Path(video_path).stem
        frame_count = 0
        processed_count = 0
        total_faces_saved = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                # Skip frames according to frame_skip parameter
                if frame_count % frame_skip != 0:
                    continue

                processed_count += 1

                # Detect faces in current frame
                bboxes, faces = self.face_detection.detect_faces(frame)

                if bboxes is not None and faces is not None and len(faces) > 0:
                    print(f"Frame {frame_count}: Found {len(faces)} face(s)")

                    # Save detected faces if requested
                    if save_frames:
                        face_filename_base = f"{video_name}_frame{frame_count:06d}"
                        saved_count = self.save_detected_faces(
                            faces, output_dir, face_filename_base
                        )
                        total_faces_saved += saved_count

                    # Visualize if requested
                    if visualize:
                        # Draw bounding boxes on frame
                        for x1, y1, x2, y2, confidence in bboxes:
                            cv2.rectangle(frame, (int(x1), int(y1)),
                                        (int(x2), int(y2)), (0, 255, 0), 2)
                            cv2.putText(frame, f'{confidence:.2f}',
                                    (int(x1), int(y1-10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                    (0, 255, 0), 1)

                # Show frame if visualizing
                if visualize:
                    # Add frame info
                    cv2.putText(frame, f'Frame: {frame_count}/{total_frames}',
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 255), 2)

                    cv2.imshow(f"Video Face Detection - Press 'q' to quit", frame)

                    # Check for quit key
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("Processing interrupted by user")
                        break

                # Print progress every 100 frames
                if processed_count % 100 == 0:
                    progress = (frame_count / total_frames) * 100
                    print(f"Progress: {progress:.1f}% ({frame_count}/{total_frames} frames)")

        finally:
            # Clean up
            cap.release()
            if visualize:
                cv2.destroyAllWindows()

        print(f"\nVideo processing complete!")
        print(f"Processed {processed_count} frames out of {total_frames}")
        if save_frames:
            print(f"Total faces detected and saved: {total_faces_saved}")

        return total_faces_saved


    def is_image_file(self, file_path: str) -> bool:
        """Check if file has a supported image extension."""
        return Path(file_path).suffix.lower() in self.supported_extensions

def main():
    """Main function to handle command line arguments and run face detection."""
    parser = argparse.ArgumentParser(description='Face Detection with MTCNN or SCRFD')
    parser.add_argument('input', help='Input image file or directory')
    parser.add_argument('-o', '--output', default='output_faces',
                       help='Output directory for detected faces (default: output_faces)')
    parser.add_argument('--detector', default='mtcnn', choices=['mtcnn', 'scrfd'],
                       help='Face detection model to use (default: mtcnn)')
    parser.add_argument('--model-path', default="models/scrfd/scrfd_500m_bnkps_shape640x640.onnx",
                       help='Path to SCRFD ONNX model file (required if detector=scrfd)')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'],
                       help='Device to run inference on (default: cpu)')
    parser.add_argument('--confidence', type=float, default=0.5,
                       help='Confidence threshold for SCRFD (default: 0.5)')
    parser.add_argument('--no-visualize', action='store_true',
                       help='Disable visualization of detections')

    args = parser.parse_args()

    # Prepare detector kwargs
    detector_kwargs = {'device': args.device}

    if args.detector == 'scrfd':
        detector_kwargs['model_path'] = args.model_path
        detector_kwargs['confidence_threshold'] = args.confidence

    # Create face detection instance
    try:
        face_detection = FaceDetection(detector_type=args.detector, **detector_kwargs)
    except Exception as e:
        print(f"Error initializing detector: {e}")
        return 1

    helper = FaceDetectionHelper(face_detection)

    # Process input
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: {args.input} does not exist")
        return 1

    if input_path.is_file():
        if helper.is_image_file(args.input):
            helper.process_single_image(args.input, args.output,
                                      visualize=not args.no_visualize)
        else:
            print(f"Error: {args.input} is not a supported image format")
            return 1
    elif input_path.is_dir():
        helper.process_directory(args.input, args.output)
    else:
        print(f"Error: {args.input} is neither a file nor a directory")
        return 1

    return 0


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        # Default demo mode
        # face_detection = FaceDetection(detector_type='mtcnn')
        # helper = FaceDetectionHelper(face_detection)
        # image_path = 'data/6faces.jpg'
        # helper.process_single_image(image_path, 'output_faces')

        face_detection = FaceDetection(detector_type='scrfd', model_path='models/scrfd/scrfd_500m_bnkps_shape640x640.onnx')
        helper = FaceDetectionHelper(face_detection)
        # helper.process_single_video("data/test_video.mp4", "output_faces", visualize=True, frame_skip=1)
        # helper.process_single_video("data/test_domain.mp4", "output_faces", visualize=True, frame_skip=1)
        helper.process_single_video("data/videos/BacNV.mp4", "output_faces", visualize=True, frame_skip=1)
        helper.process_single_video("data/videos/DungTT.mp4", "output_faces", visualize=True, frame_skip=1)
        helper.process_single_video("data/videos/DuongLX.mp4", "output_faces", visualize=True, frame_skip=1)
        helper.process_single_video("data/videos/HuyNQ.mp4", "output_faces", visualize=True, frame_skip=1)




    else:
        sys.exit(main())

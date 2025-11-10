# import torch
from torchvision import transforms
from face_alignment import align
from backbones import get_model

import numpy as np
import os
import glob
from pathlib import Path
from sklearn.cluster import KMeans
from abc import ABC, abstractmethod
from typing import List, Tuple, Dict, Optional, Union

import cv2
import struct
from PIL import Image
import onnxruntime as ort

from detection import FaceDetection

class FaceRecognition:
    """Handles face embedding model loading and inference"""
    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"EdgeFace model not found: {model_path}")
        self.session = None
        self.transform = None
        self._load_model(model_path)
        self._setup_transform()
        self.num_representatives = 3
        self.db_embeddings = {}
        self.threshold = 0.7

        self.test_count = 0

    def _load_model(self, model_path: str):
        try:
            providers = ['CPUExecutionProvider']
            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = 4
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if ort.get_device() == 'GPU':
                providers.insert(0, 'CUDAExecutionProvider')
            self.session = ort.InferenceSession(
                model_path,
                providers=providers,
                sess_options=sess_options
            )
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
            print(f"ONNX model loaded successfully")
        except Exception as e:
            raise RuntimeError(f"Failed to load ONNX model: {e}")

    def _setup_transform(self):
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    def set_num_representatives(self, num_representatives: int = 3):
        self.num_representatives = num_representatives

    def set_threshold(self, threshold: float = 0.7):
        self.threshold = threshold

    def clean_user_embeddings(self, user: str, output_dir: str = "db_embeddings"):
        """Remove embeddings for a single user from memory and disk"""
        if user in self.db_embeddings:
            del self.db_embeddings[user]
            print(f"Removed embeddings for user '{user}' from memory")
        else:
            print(f"No embeddings found for user '{user}' in memory")
        try:
            user_file = os.path.join(output_dir, f"{user}_embeddings.npz")
            if os.path.exists(user_file):
                os.remove(user_file)
                print(f"Removed file: {user_file}")
            else:
                print(f"No embedding file found for user '{user}' on disk")
        except Exception as e:
            print(f"Error removing file for user '{user}': {e}")

    def clean_all_embeddings(self, output_dir: str = "db_embeddings"):
        self.db_embeddings.clear()
        try:
            if os.path.exists(output_dir):
                for file_path in glob.glob(os.path.join(output_dir, "*_embeddings.npz")):
                    os.remove(file_path)
                    print(f"Removed file: {file_path}")
        except Exception as e:
            print(f"Error removing files from {output_dir}: {e}")

    def get_embedding(self, aligned_face: Image.Image) -> Optional[np.ndarray]:
        try:
            transformed_input = self.transform(aligned_face)
            input_array = transformed_input.unsqueeze(0).numpy()
            outputs = self.session.run([self.output_name], {self.input_name: input_array})
            return outputs[0].flatten()
        except Exception as e:
            print(f"Error extracting embedding: {e}")
            return None

    def save_user_embeddings(self, user: str, output_dir: str = "db_embeddings", type: str = "npz", override: bool = False):
        """Save embeddings for a single user in npz or binary formats"""
        try:
            # os.makedirs(output_dir, exist_ok=True)
            # if user not in self.db_embeddings:
            #     print(f"No embeddings found for user '{user}'")
            #     return
            embeddings_array = np.array(self.db_embeddings[user])
            if type == "npz":
                user_file = os.path.join(output_dir, f"{user}_embeddings.npz")
                if not override and os.path.exists(user_file):
                    print(f"User embeddings npz file already exists: '{user_file}'")
                    return
                np.savez_compressed(user_file, embeddings=embeddings_array)
                print(f"Saved {len(embeddings_array)} embeddings for user '{user}' to {user_file}")
            elif type == "bin":
                user_file = os.path.join(output_dir, f"{user}_embeddings.bin")
                if not override and os.path.exists(user_file):
                    print(f"User embeddings bin file already exists: '{user_file}'")
                    return
                with open(user_file, 'wb') as f:
                    num_embeddings = len(embeddings_array)
                    f.write(struct.pack('<H', num_embeddings))  # '<H' for little-endian uint16_t
                    embeddings_flat = embeddings_array.flatten().astype(np.float32)
                    f.write(embeddings_flat.tobytes())

                print(f"Saved binary embeddings for user '{user}' to {user_file}")
            else:
                raise ValueError(f"Unsupported save type: {type}. Use 'npz' or 'bin'.")
        except Exception as e:
            print(f"Error saving embeddings for user '{user}': {e}")

    def save_all_embeddings(self, output_dir: str = "db_embeddings", type: str = "npz", override: bool = False):
        """Save embeddings for all users as individual files"""
        try:
            os.makedirs(output_dir, exist_ok=True)
            for user in self.db_embeddings.keys():
                self.save_user_embeddings(user, output_dir, type, override)
        except Exception as e:
            print(f"Error saving database embeddings: {e}")

    def load_user_embeddings(self, file_path: str, override: bool = False):
        """Load embeddings for a single user from .npz file"""
        try:
            if not os.path.exists(file_path):
                print(f"Embeddings file not found: {file_path}")
                return
            filename = os.path.basename(file_path)
            user = filename.replace('_embeddings.npz', '')
            if not override and user in self.db_embeddings:
                print(f"The database already have '{user}' user")
                return
            data = np.load(file_path)
            embeddings = data['embeddings']
            self.db_embeddings[user] = embeddings.tolist()
            print(f"Loaded {len(embeddings)} embeddings for user '{user}' from {file_path}")
        except Exception as e:
            print(f"Error loading embeddings from {file_path}: {e}")

    def load_all_embeddings(self, input_dir: str = "db_embeddings", override: bool = False):
        """Load embeddings for all users from individual files"""
        try:
            if not os.path.exists(input_dir):
                print(f"Embeddings directory not found: {input_dir}")
                return
            pattern = os.path.join(input_dir, "*_embeddings.npz")
            embedding_files = glob.glob(pattern)
            for file_path in embedding_files:
                filename = os.path.basename(file_path)
                user = filename.replace('_embeddings.npz', '')
                if not override and user in self.db_embeddings:
                    print(f"The database already have '{user}' user")
                    continue
                try:
                    data = np.load(file_path)
                    embeddings = data['embeddings']
                    self.db_embeddings[user] = embeddings.tolist()
                    print(f"Loaded {len(embeddings)} embeddings for user '{user}'")
                except Exception as e:
                    print(f"Error loading embeddings from {file_path}: {e}")
                    continue
        except Exception as e:
            print(f"Error loading all embeddings: {e}")

    def insert_db_embeddings(self, aligned_faces: List[Image.Image], user: str, blur_threshold: float = 100.0, override: bool = False):
        if not override and user in self.db_embeddings:
            print(f"The database already have '{user}' user")
            return
        embeddings = []
        clear_faces = []
        for i, aligned_face in enumerate(aligned_faces):
            if not self.is_blurry(aligned_face, blur_threshold):
                embedding = self.get_embedding(aligned_face)
                if embedding is not None:
                    embeddings.append(embedding)
                    clear_faces.append(aligned_face)
            else:
                print(f"  Skipped blurry face {i}")
        if len(embeddings) == 0:
            print("No clear faces found")
            return
        embeddings = np.array(embeddings)
        if len(embeddings) < self.num_representatives:
            return embeddings, list(range(len(embeddings)))
        kmeans = KMeans(n_clusters=self.num_representatives, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(embeddings)
        for cluster_id in range(self.num_representatives):
            cluster_mask = cluster_labels == cluster_id
            cluster_embeddings = embeddings[cluster_mask]
            if len(cluster_embeddings) > 0:
                median_embedding = np.median(cluster_embeddings, axis=0)
                self.db_embeddings.setdefault(user, []).append(median_embedding)

    def is_blurry(self, image: Image.Image, threshold: float = 100.0) -> bool:
        img_array = np.array(image)
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        variance = laplacian.var()
        return variance < threshold

    def euclidean_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Calculate Euclidean similarity between two embeddings"""
        distance = np.linalg.norm(embedding1 - embedding2)
        return 1 / (1 + distance)

    def cosine_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Calculate cosine similarity between two embeddings"""
        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        return dot_product / (norm1 * norm2)

    def find_best_match(self, embedding: np.ndarray) -> Tuple[str, float]:
            """Find the best user match for the provided embedding"""
            if not self.db_embeddings:
                return "Unknown", 0.0

            best_user = "Unknown"
            best_similarity = 0.0

            for user, user_embeddings in self.db_embeddings.items():
                max_similarity = 0.0
                for stored_embedding in user_embeddings:
                    similarity = self.cosine_similarity(embedding, stored_embedding)
                    max_similarity = max(max_similarity, similarity)

                if max_similarity > best_similarity:
                    best_similarity = max_similarity
                    best_user = user

            if best_similarity >= self.threshold:
                return best_user, best_similarity
            else:
                return "Unknown", best_similarity

    def auto_threshold(self, type: str = '2_std'):
        """Automatically determine optimal threshold based on stored embeddings"""
        if not self.db_embeddings:
            print("No embeddings loaded in database.")
            return
        all_similarities = []
        person_names = list(self.db_embeddings.keys())
        n = len(person_names)
        if n < 2:
            print("Need at least 2 persons to calculate threshold.")
            return
        for i in range(n):
            embeddings_a = self.db_embeddings[person_names[i]]
            for j in range(i + 1, n):
                embeddings_b = self.db_embeddings[person_names[j]]
                for emb_a in embeddings_a:
                    for emb_b in embeddings_b:
                        similarity = self.cosine_similarity(np.array(emb_a), np.array(emb_b))
                        all_similarities.append(similarity)
        if not all_similarities:
            print("Not enough embeddings to calculate threshold.")
            return None
        if type == 'max_diff':
            suggested_threshold = round(np.max(all_similarities), 2)
        elif type.endswith('_std'):
            try:
                n = float(type.split('_')[0])
                mean_similarity = np.mean(all_similarities)
                std_deviation = np.std(all_similarities)
                suggested_threshold = round(mean_similarity + n * std_deviation, 2)
            except (ValueError, IndexError):
                raise ValueError(f"Invalid threshold type format: {type}. Use 'max_diff' or 'n_std' (e.g., '1_std', '2_std')")
        else:
            raise ValueError(f"Unknown threshold type: {type}. Use 'max_diff' or 'n_std' (e.g., '1_std', '2_std')")

        print(f"Calculated auto threshold ({type}): {suggested_threshold:.2f}")
        self.threshold = suggested_threshold

    def recognition(self, aligned_face: Image.Image):
        embedding = self.get_embedding(aligned_face)
        if embedding is None:
            return "Unknown", 0.0
        # user, similarity = self.find_best_match(embedding)
        # if user == "DuongLX":
        #     self.test_count += 1
        #     aligned_face.save(f"tests/scrfd/DuongLX_{self.test_count}.jpg")
        # return user, similarity
        return self.find_best_match(embedding)


class FaceRecognitionHelper:
    """Helper class for face recognition visualization and processing."""
    def __init__(self, face_recognition: FaceRecognition, face_detection: Optional[FaceDetection] = None):
        self.face_recognition = face_recognition
        self.face_detection = face_detection
        self.supported_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}

    def create_db_embeddings(self, input_dir: str):
        """
        Create database embeddings from a directory structure where each subdirectory
        represents a user and contains their face images.

        Args:
            input_dir: Root directory containing user subdirectories
        """
        if not os.path.exists(input_dir):
            print(f"Error: Input directory does not exist: {input_dir}")
        subdirs = [d for d in os.listdir(input_dir)
                   if os.path.isdir(os.path.join(input_dir, d))]
        if not subdirs:
            print(f"No subdirectories found in {input_dir}")
            return
        print(f"Found {len(subdirs)} user directories to process")
        for user_name in subdirs:
            user_dir = os.path.join(input_dir, user_name)
            print(f"\nProcessing user: {user_name}")
            image_files = []
            for ext in self.supported_extensions:
                image_files.extend(glob.glob(os.path.join(user_dir, f"*{ext}")))
                image_files.extend(glob.glob(os.path.join(user_dir, f"*{ext.upper()}")))
            if not image_files:
                print(f"  No images found for user {user_name}")
                continue
            print(f"  Found {len(image_files)} images")

            all_faces = []
            for image_path in image_files:
                frame = cv2.imread(image_path)
                if frame is None:
                    print(f"  Warning: Could not read image {image_path}")
                    continue
                bboxes, faces = self.face_detection.detect_faces(frame)
                if faces is None or len(faces) == 0:
                    print(f"  No faces detected in {image_path}")
                    continue
                if len(faces) >= 2:
                    print(f"  WARNING: {len(faces)} faces detected in {image_path} - skip this")
                    continue
                all_faces.extend(faces)
            if all_faces:
                print(f"  Creating embeddings from {len(all_faces)} face images for user {user_name}")
                self.face_recognition.insert_db_embeddings(all_faces, user_name)
                print(f"  Successfully created embeddings for user {user_name}")
            else:
                print(f"  No valid faces found for user {user_name}")

        print(f"\nDatabase creation complete. Total users in database: {len(self.face_recognition.db_embeddings)}")

    def create_db_from_videos(self, input_dir: str):
        """
        Create database embeddings from video files where each video
        is named as <user_name>.mp4

        Args:
            input_dir: Directory containing video files
        """
        if not os.path.exists(input_dir):
            print(f"Error: Input directory does not exist: {input_dir}")
            return

        # Get all video files
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
        video_files = []
        for ext in video_extensions:
            video_files.extend(glob.glob(os.path.join(input_dir, f"*{ext}")))
            video_files.extend(glob.glob(os.path.join(input_dir, f"*{ext.upper()}")))
            # video_files.extend(glob.glob(os.path.join(input_dir, f"HuyNQ*{ext}")))

        if not video_files:
            print(f"No video files found in {input_dir}")
            return

        print(f"Found {len(video_files)} video files to process")

        for video_path in video_files:
            # Extract user name from filename
            filename = os.path.basename(video_path)
            user_name = os.path.splitext(filename)[0]

            print(f"\nProcessing video for user: {user_name}")
            print(f"  Video file: {filename}")

            # Open video
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"  Error: Could not open video {video_path}")
                continue

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = int(cap.get(cv2.CAP_PROP_FPS))

            # Sample frames at intervals (e.g., every 30 frames or 1 second)
            # sample_interval = max(1, fps)  # Sample approximately every second

            all_faces = []
            frame_count = 0
            # processed_frames = 0

            print(f"  Total frames: {total_frames}, FPS: {fps}")
            # print(f"  Sampling every {sample_interval} frames")

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Only process frames at the sampling interval
                # if frame_count % sample_interval == 0:
                bboxes, faces = self.face_detection.detect_faces(frame)
                if faces is not None and len(faces) > 0:
                    # Only use frames with single face for better quality
                    if len(faces) == 1:
                        all_faces.extend(faces)
                    elif len(faces) > 1:
                        print(f"    Frame {frame_count}: Multiple faces detected, skipping")

                    # # Save face images for debugging/verification
                    # for j, face in enumerate(faces):
                    #     face_path = f"data/tests/db/scrfd_new/{user_name}_frame_{frame_count}_face_{j}.jpg"
                    #     # face_path = f"data/tests/db/mtcnn/{user_name}_frame_{frame_count}_face_{j}.jpg"
                    #     # face_path = f"data/tests/db/scrfd/{user_name}_frame_{frame_count}_face_{j}.jpg"
                    #     face.save(face_path)
                    #     # cv2.imwrite(face_path, face)
                frame_count += 1
                # processed_frames += 1
                # Progress update
                if frame_count % 50 == 0:
                    print(f"    Processed {frame_count} sampled frames, collected {len(all_faces)} faces")



                # Limit number of faces to avoid excessive processing
                # if len(all_faces) >= 100:
                #     print(f"    Reached maximum of 100 faces, stopping extraction")
                #     break

            cap.release()

            if all_faces:
                print(f"  Creating embeddings from {len(all_faces)} face images for user {user_name}")
                self.face_recognition.insert_db_embeddings(all_faces, user_name)
                print(f"  Successfully created embeddings for user {user_name}")
            else:
                print(f"  No valid faces found for user {user_name}")

        print(f"\nDatabase creation complete. Total users in database: {len(self.face_recognition.db_embeddings)}")

    def visualize_recognitions(self, frame: np.ndarray, bboxes: List[List[float]], results: List[Tuple[str, float]]) -> None:
        """
        Visualize face recognition results on the frame.

        Args:
            frame: Input image frame
            bboxes: List of bounding boxes for detected faces
            results: List of recognition results (name, confidence) for each face
        """
        for i, (bbox, result) in enumerate(zip(bboxes, results)):
            x1, y1, x2, y2 = map(int, bbox[:4])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            if result:
                user_name, confidence = result
                if user_name == "Unknown":
                    color = (0, 0, 255)  # Red for unknown faces
                else:
                    color = (0, 255, 0)  # Green for recognized faces
            label = f"{user_name}: {confidence:.2f}"

            # font = cv2.FONT_HERSHEY_SIMPLEX
            # font_scale = 0.6
            # thickness = 2
            # (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)
            # cv2.rectangle(frame, (x1, y1 - text_height - baseline - 5),
            #              (x1 + text_width, y1), color, -1)
            # cv2.putText(frame, label, (x1, y1 - baseline - 5),
            #            font, font_scale, (255, 255, 255), thickness)
                        # Improved text display with better styling

            x1, y1, x2, y2, detection_conf = bbox
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(frame, label, (int(x1), int(y1) - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        cv2.imshow('Face Recognition', frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return frame

    def process_single_video(self, video_path: str):
        """
        Process a single video for face recognition.

        Args:
            video_path: Path to the input video file
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            bboxes, faces = self.face_detection.detect_faces(frame)
            if faces is not None and len(faces) > 0:
                results = []
                for face in faces:
                    result = self.face_recognition.recognition(face)
                    results.append(result)
                cv2.imshow('Face Recognition Video', self.visualize_recognitions(frame, bboxes, results))
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        cap.release()

    def compare_2_images(self, image1_path: str, image2_path: str) -> float:
        image1 = cv2.imread(image1_path)
        image2 = cv2.imread(image2_path)
        image1_pil = Image.fromarray(cv2.cvtColor(image1, cv2.COLOR_BGR2RGB))
        image2_pil = Image.fromarray(cv2.cvtColor(image2, cv2.COLOR_BGR2RGB))
        embedding1 = self.face_recognition.get_embedding(image1_pil)
        embedding2 = self.face_recognition.get_embedding(image2_pil)
        return self.face_recognition.cosine_similarity(embedding1, embedding2)

    def compare_2_directories(self, dir1: str, dir2: str):
        similarities = []
        for frame_idx in range(261):
            image1_path = os.path.join(dir1, f"HuyNQ_frame_{frame_idx}_face_0.jpg")
            image2_path = os.path.join(dir2, f"HuyNQ_frame_{frame_idx}_face_0.jpg")
            if os.path.exists(image1_path) and os.path.exists(image2_path):
                similarity = self.compare_2_images(image1_path, image2_path)
                similarities.append(similarity)
                print(f"HuyNQ_frame_{frame_idx}_face_0.jpg: {similarity}")
        print(f"Max similarity: {max(similarities)}")
        print(f"Min similarity: {min(similarities)}")
        print(f"Mean similarity: {np.mean(similarities)}")
        print(f"Std similarity: {np.std(similarities)}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Face Recognition System')
    parser.add_argument('--create_db', type=str, help='Create database embeddings from directory')
    parser.add_argument('--recognize', type=str, help='Recognize faces in a single image')
    parser.add_argument('--model_path', type=str, default='models/edgeface/edgeface_xs_gamma_06.onnx',
                       help='Path to face recognition model')

    args = parser.parse_args()

    face_recognition = FaceRecognition(model_path=args.model_path)
    # face_detection = FaceDetection(detector_type='mtcnn')
    face_detection = FaceDetection(detector_type='scrfd', model_path='models/scrfd_500m_bnkps_shape640x640.onnx')
    face_recognition.set_threshold(0.6)
    face_recognition.set_num_representatives(3)
    recognition_helper = FaceRecognitionHelper(face_recognition, face_detection)

    if args.create_db:
        # recognition_helper.create_db_embeddings(args.create_db)
        recognition_helper.create_db_from_videos(args.create_db)
        face_recognition.save_all_embeddings()
        # face_recognition.save_all_embeddings(type='bin')
        # recognition_helper.compare_2_directories('data/tests/db/mtcnn', 'data/tests/db/scrfd')
        # recognition_helper.compare_2_directories('data/tests/db/mtcnn', 'data/tests/db/scrfd_mtcnn')
        # recognition_helper.compare_2_directories('data/tests/db/mtcnn', 'data/tests/db/scrfd_new')

    elif args.recognize:
        face_recognition.load_all_embeddings()
        # face_recognition.load_all_embeddings('data/db_embeddings_mtcnn/')
        # face_recognition.load_all_embeddings('data/db_embeddings/')

        # recognition_helper.process_single_video(args.recognize)
        # if not os.path.exists(args.recognize):
        #     print(f"Error: Image file does not exist: {args.recognize}")
        #     return
        # face_recognition.load_all_embeddings()
        # # face_detection = FaceDetection(detector_type='mtcnn')
        # # face_detection = FaceDetection(detector_type='scrfd', model_path='models/scrfd/scrfd_500m_bnkps_shape640x640.onnx')
        frame = cv2.imread(args.recognize)
        if frame is None:
            print(f"Error: Could not read image {args.recognize}")
            return
        bboxes, faces = face_detection.detect_faces(frame)
        if faces is None or len(faces) == 0:
            print(f"No faces detected in {args.recognize}")
            return
        print(f"Found {len(faces)} face(s) in {args.recognize}")
        results = []
        for i, face in enumerate(faces):
            result = face_recognition.recognition(face)
            if result:
                user_name, confidence = result
                print(f"  Face {i+1}: {user_name} (confidence: {confidence:.4f})")
                results.append((user_name, confidence))
            else:
                print(f"  Face {i+1}: Unknown")
                results.append(("Unknown", 0.0))

        recognition_helper.visualize_recognitions(frame, bboxes, results)

    else:
        print("Please specify either --create_db or --recognize option")


if __name__ == "__main__":
    main()

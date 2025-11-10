import onnxruntime as ort
import cv2
import numpy as np
import os
from PIL import Image
from torchvision import transforms
from typing import Dict, List, Tuple, Optional
from face_alignment import mtcnn
import time
import argparse
import threading
import queue
import subprocess
from datetime import datetime
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
from recognition import FaceRecognition, FaceRecognitionHelper, FaceDetection

class CameraApp:
    def __init__(self, window, window_title):
        self.window = window
        self.window.title(window_title)
        self.video_source = 0
        self.vid = cv2.VideoCapture(self.video_source)

        self.frame_count = 0
        self.fps_display = 0
        self.display_start_time = time.time()
        self.registration_captures = 0
        self.last_capture_time = 0
        self.capture_interval = 1.0

        self.face_detection = FaceDetection(detector_type='scrfd', model_path='models/scrfd_500m_bnkps_shape640x640.onnx')
        # self.face_recognition = FaceRecognition(model_path='models/edgeface_xs_gamma_06.onnx')
        self.face_recognition = FaceRecognition(model_path='models/edgeface_xxs.onnx')
        self.recognition_helper = FaceRecognitionHelper(self.face_recognition, self.face_detection)
        try:
            self.face_recognition.load_all_embeddings()
        except Exception:
            pass
        self.mode = "recognition"
        self.enrolling = False
        self.registration_name = ""
        self.is_recording = False

        self.main_frame = tk.Frame(window)
        self.main_frame.pack(fill=tk.BOTH, expand=True)

        self.left_frame = tk.Frame(self.main_frame)
        self.left_frame.pack(side=tk.LEFT, padx=10, pady=10)

        self.right_frame = tk.Frame(self.main_frame)
        self.right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=10, pady=10)

        self.canvas = tk.Canvas(self.left_frame, width=640, height=480)
        self.canvas.pack()

        style = ttk.Style()
        style.theme_use('alt')
        style.configure('Group.TLabelframe.Label', font=('Segoe UI', 10, 'bold'), foreground="#000000")

        self.notebook = ttk.Notebook(self.right_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.face_recognition_tab = ttk.Frame(self.notebook)
        self.registration_tab = ttk.Frame(self.notebook)
        self.settings_tab = ttk.Frame(self.notebook)
        self.devices_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.face_recognition_tab, text="Recognition")
        self.notebook.add(self.registration_tab, text="Registration")
        self.notebook.add(self.devices_tab, text="Devices")
        self.notebook.add(self.settings_tab, text="Settings")

        self.create_face_recognition_tab()
        self.create_registration_tab()
        self.create_devices_tab()
        self.create_settings_tab()

        self.notebook.bind('<<NotebookTabChanged>>', self.on_tab_changed)

        self.update()
        self.window.protocol('WM_DELETE_WINDOW', self.on_closing)
        self.window.mainloop()

    def on_tab_changed(self, event):
        tab_id = self.notebook.index(self.notebook.select())
        if tab_id == 1:
            # Registration tab
            self.mode = "registration"
            self.enrolling = False
            self.registration_name = ""
            self.user_name_var.set("")
            self.add_user_msg_var.set("")
            threshold = None
            try:
                threshold = self.face_recognition.auto_threshold()
            except Exception:
                threshold = None
            if threshold is not None:
                self.auto_threshold_var.set(f"{threshold:.2f}")
        elif tab_id == 2:
            # Devices tab - camera-only preview (no recognition)
            self.mode = "camera"
            self.enrolling = False
            self.registration_name = ""
            # do not change recognition-related UI state; just show raw camera
            self.device_status_var.set("")
        else:
            # Recognition or Settings tabs
            self.mode = "recognition"
            self.enrolling = False
            self.registration_name = ""

    def create_face_recognition_tab(self):
        config_frame = ttk.LabelFrame(self.face_recognition_tab, text="Configuration", style='Group.TLabelframe')
        config_frame.pack(fill=tk.X, padx=10, pady=10)

        ttk.Label(config_frame, text="Camera idx:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.camera_idx_var = tk.StringVar(value="0")
        self.camera_idx_combo = ttk.Combobox(config_frame, textvariable=self.camera_idx_var, values=["0", "1", "2"], width=10)
        self.camera_idx_combo.grid(row=0, column=1, sticky=tk.W, pady=2)

        ttk.Label(config_frame, text="Face detection threshold:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.face_det_thresh_var = tk.StringVar(value="0.5")
        self.face_det_thresh_entry = ttk.Entry(config_frame, textvariable=self.face_det_thresh_var, width=10)
        self.face_det_thresh_entry.grid(row=1, column=1, sticky=tk.W, pady=2)

        ttk.Label(config_frame, text="Face recognition threshold:").grid(row=2, column=0, sticky=tk.W, pady=2)
        self.face_rec_thresh_var = tk.StringVar(value="0.7")
        self.face_rec_thresh_entry = ttk.Entry(config_frame, textvariable=self.face_rec_thresh_var, width=10)
        self.face_rec_thresh_entry.grid(row=2, column=1, sticky=tk.W, pady=2)

        self.auto_var = tk.BooleanVar(value=False)
        self.auto_check = ttk.Checkbutton(config_frame, text="Auto", variable=self.auto_var, command=self.toggle_auto)
        self.auto_check.grid(row=2, column=2, sticky=tk.W, padx=10)

        ttk.Label(config_frame, text="Frame Stride:").grid(row=3, column=0, sticky=tk.W, pady=2)
        self.frame_stride_var = tk.IntVar(value=1)
        self.frame_stride_entry = ttk.Entry(config_frame, textvariable=self.frame_stride_var, width=10)
        self.frame_stride_entry.grid(row=3, column=1, sticky=tk.W, pady=2)

        btn_frame = ttk.Frame(config_frame)
        btn_frame.grid(row=4, column=0, columnspan=3, pady=10)
        self.apply_btn = ttk.Button(btn_frame, text="Apply", command=self.apply_face_recognition)
        self.default_btn = ttk.Button(btn_frame, text="Default", command=self.set_default_face_recognition)
        self.save_default_btn = ttk.Button(btn_frame, text="Save as Default", command=self.save_face_recognition_default)
        self.apply_btn.pack(side=tk.LEFT, padx=(0, 10))
        self.default_btn.pack(side=tk.LEFT, padx=(0, 10))
        self.save_default_btn.pack(side=tk.LEFT)

    def toggle_auto(self):
        if self.auto_var.get():
            self.face_rec_thresh_entry.config(state="disabled")
        else:
            self.face_rec_thresh_entry.config(state="normal")

    def apply_face_recognition(self):
        pass

    def set_default_face_recognition(self):
        self.camera_idx_var.set("0")
        self.face_det_thresh_var.set("0.5")
        self.face_rec_thresh_var.set("0.7")
        self.auto_var.set(False)
        self.frame_stride_var.set(1)
        self.toggle_auto()

    def save_face_recognition_default(self):
        pass

    def create_registration_tab(self):
        config_frame = ttk.LabelFrame(self.registration_tab, text="Configuration", style='Group.TLabelframe')
        config_frame.pack(fill=tk.X, padx=10, pady=10)

        ttk.Label(config_frame, text="Camera idx:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.add_camera_idx_var = tk.StringVar(value="0")
        self.add_camera_idx_combo = ttk.Combobox(config_frame, textvariable=self.add_camera_idx_var, values=["0", "1", "2"], width=10)
        self.add_camera_idx_combo.grid(row=0, column=1, sticky=tk.W, pady=2)

        ttk.Label(config_frame, text="Face detection threshold:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.add_face_det_thresh_var = tk.StringVar(value="0.5")
        self.add_face_det_thresh_entry = ttk.Entry(config_frame, textvariable=self.add_face_det_thresh_var, width=10)
        self.add_face_det_thresh_entry.grid(row=1, column=1, sticky=tk.W, pady=2)

        ttk.Label(config_frame, text="Capture Interval (s):").grid(row=2, column=0, sticky=tk.W, pady=2)
        self.capture_interval_var = tk.StringVar(value="1")
        self.capture_interval_entry = ttk.Entry(config_frame, textvariable=self.capture_interval_var, width=10)
        self.capture_interval_entry.grid(row=2, column=1, sticky=tk.W, pady=2)

        ttk.Label(config_frame, text="Number of Representative Embeddings:").grid(row=3, column=0, sticky=tk.W, pady=2)
        self.num_embeddings_var = tk.IntVar(value=5)
        self.num_embeddings_entry = ttk.Entry(config_frame, textvariable=self.num_embeddings_var, width=10)
        self.num_embeddings_entry.grid(row=3, column=1, sticky=tk.W, pady=2)

        btn_frame = ttk.Frame(config_frame)
        btn_frame.grid(row=4, column=0, columnspan=2, pady=10)
        self.add_apply_btn = ttk.Button(btn_frame, text="Apply", command=self.apply_registration)
        self.add_default_btn = ttk.Button(btn_frame, text="Default", command=self.set_default_registration)
        self.add_save_default_btn = ttk.Button(btn_frame, text="Save as Default", command=self.save_registration_default)
        self.add_apply_btn.pack(side=tk.LEFT, padx=(0, 10))
        self.add_default_btn.pack(side=tk.LEFT, padx=(0, 10))
        self.add_save_default_btn.pack(side=tk.LEFT)

        add_user_frame = ttk.LabelFrame(self.registration_tab, text="Add User", style='Group.TLabelframe')
        add_user_frame.pack(fill=tk.X, padx=10, pady=10)

        ttk.Label(add_user_frame, text="User Name:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.user_name_var = tk.StringVar()
        self.user_name_entry = ttk.Entry(add_user_frame, textvariable=self.user_name_var, width=20)
        self.user_name_entry.grid(row=0, column=1, sticky=tk.W, pady=2)

        ttk.Label(add_user_frame, text="Auto recognition threshold:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.auto_threshold_var = tk.StringVar(value="0")
        self.auto_threshold_entry = ttk.Entry(add_user_frame, textvariable=self.auto_threshold_var, width=10, state="readonly")
        self.auto_threshold_entry.grid(row=1, column=1, sticky=tk.W, pady=2)

        # Message label for errors/info
        self.add_user_msg_var = tk.StringVar()
        self.add_user_msg_label = ttk.Label(add_user_frame, textvariable=self.add_user_msg_var, foreground="red")
        self.add_user_msg_label.grid(row=2, column=0, columnspan=2, pady=2)

        self.is_capturing = False
        self.start_stop_btn = ttk.Button(add_user_frame, text="Start", command=self.toggle_capture)
        self.start_stop_btn.grid(row=3, column=0, columnspan=2, pady=10)
        add_user_frame.grid_columnconfigure(0, weight=1)
        add_user_frame.grid_columnconfigure(1, weight=1)

    def apply_registration(self):
        pass

    def set_default_registration(self):
        self.add_camera_idx_var.set("0")
        self.add_face_det_thresh_var.set("0.5")
        self.capture_interval_var.set("1")
        self.num_embeddings_var.set(5)

    def save_registration_default(self):
        pass

    def toggle_capture(self):
        if not self.is_capturing:
            user_name = self.user_name_var.get().strip()
            self.add_user_msg_var.set("")
            if not user_name:
                self.add_user_msg_var.set("User name is required.")
                return
            if user_name in self.face_recognition.db_embeddings:
                self.add_user_msg_var.set(f"'{user_name}' already exists. Remove the user in 'Settings' tab.")
                return
            self.is_capturing = True
            self.start_stop_btn.config(text="Stop")
            self.registration_name = user_name
            self.enrolling = True
            # in-memory collection of captured aligned faces
            self._registration_faces = []

            self.add_camera_idx_combo.config(state="disabled")
            self.add_face_det_thresh_entry.config(state="disabled")
            self.capture_interval_entry.config(state="disabled")
            self.num_embeddings_entry.config(state="disabled")
            self.add_apply_btn.config(state="disabled")
            self.add_default_btn.config(state="disabled")
            self.add_save_default_btn.config(state="disabled")

            os.makedirs(os.path.join("db_embeddings"), exist_ok=True)
        else:
            self.is_capturing = False
            self.start_stop_btn.config(text="Start")
            self.user_name_var.set("")
            self.registration_captures = 0
            self.enrolling = False
            user_name = self.registration_name
            if user_name:
                # create representative embeddings from collected faces in memory
                try:
                    if hasattr(self, '_registration_faces') and self._registration_faces:
                        self.face_recognition.insert_db_embeddings(self._registration_faces, user_name)
                        # persist embeddings to disk
                        try:
                            self.face_recognition.save_user_embeddings(user_name, output_dir="db_embeddings")
                        except Exception:
                            pass
                except Exception as e:
                    print(f"Error creating embeddings for {user_name}: {e}")
                if user_name in self.face_recognition.db_embeddings:
                    users = list(self.user_combo['values'])
                    if user_name not in users:
                        users.append(user_name)
                        users.sort()
                        self.user_combo['values'] = users
            self.registration_name = ""
            try:
                threshold = self.face_recognition.auto_threshold()
                if threshold is not None:
                    self.auto_threshold_var.set(f"{threshold:.2f}")
            except Exception:
                pass

            self.add_camera_idx_combo.config(state="normal")
            self.add_face_det_thresh_entry.config(state="normal")
            self.capture_interval_entry.config(state="normal")
            self.num_embeddings_entry.config(state="normal")
            self.add_apply_btn.config(state="normal")
            self.add_default_btn.config(state="normal")
            self.add_save_default_btn.config(state="normal")
            self.add_apply_btn.config(state="normal")
            self.add_default_btn.config(state="normal")
            self.add_save_default_btn.config(state="normal")

    def create_settings_tab(self):
        frame = ttk.Frame(self.settings_tab)
        frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        # Model selection frame (styled like Recognition tab)
        model_frame = ttk.LabelFrame(frame, text="Models", style='Group.TLabelframe')
        model_frame.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(model_frame, text="Detection:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.detection_model_var = tk.StringVar(value="scrfd")
        self.detection_model_combo = ttk.Combobox(model_frame, textvariable=self.detection_model_var, values=["mtcnn", "scrfd"], width=12)
        self.detection_model_combo.grid(row=0, column=1, sticky=tk.W, pady=2)
        # bind to change to enable/disable SCRFD selection
        self.detection_model_combo.bind('<<ComboboxSelected>>', self._on_detection_model_change)

        ttk.Label(model_frame, text="SCRFD:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.scrfd_model_path_var = tk.StringVar(value="scrfd_500m_bnkps_shape640x640.onnx")
        # combobox will be populated from ./models
        self.scrfd_model_combo = ttk.Combobox(model_frame, textvariable=self.scrfd_model_path_var, values=[], width=32)
        self.scrfd_model_combo.grid(row=1, column=1, sticky=tk.W, pady=2)

        ttk.Label(model_frame, text="Recognition:").grid(row=2, column=0, sticky=tk.W, pady=2)
        self.recognition_model_path_var = tk.StringVar(value="edgeface_xxs.onnx")
        self.recognition_model_combo = ttk.Combobox(model_frame, textvariable=self.recognition_model_path_var, values=[], width=32)
        self.recognition_model_combo.grid(row=2, column=1, sticky=tk.W, pady=2)

        btn_frame = ttk.Frame(model_frame)
        btn_frame.grid(row=3, column=0, columnspan=2, pady=8)
        self.apply_models_btn = ttk.Button(btn_frame, text="Apply Models", command=self.apply_model_settings)
        self.apply_models_btn.pack(side=tk.LEFT, padx=(0, 10))
        refresh_models_btn = ttk.Button(btn_frame, text="Refresh Models", command=self.refresh_model_lists)
        refresh_models_btn.pack(side=tk.LEFT)

        self.settings_msg_var = tk.StringVar()
        self.settings_msg_label = ttk.Label(model_frame, textvariable=self.settings_msg_var, foreground="red")
        self.settings_msg_label.grid(row=4, column=0, columnspan=2, sticky=tk.W)

        # populate model lists from ./models
        try:
            self.refresh_model_lists()
        except Exception:
            # ignore if helper not available yet (shouldn't happen)
            pass

        # ensure SCRFD combobox enabled/disabled according to selection
        try:
            self._on_detection_model_change()
        except Exception:
            pass

        # Users frame
        user_frame = ttk.LabelFrame(frame, text="Users", style='Group.TLabelframe')
        user_frame.pack(fill=tk.X, pady=(6, 10))
        self.user_combo_var = tk.StringVar()
        initial_users = list(self.face_recognition.db_embeddings.keys())
        initial_users.sort()
        self.user_combo = ttk.Combobox(user_frame, textvariable=self.user_combo_var, values=initial_users, width=15)
        self.user_combo.grid(row=0, column=0, sticky=tk.W, padx=6, pady=6)
        remove_user_btn = ttk.Button(user_frame, text="Remove selected user", command=self.remove_selected_user)
        remove_user_btn.grid(row=0, column=1, sticky=tk.W, padx=6, pady=6)

        # Maintenance / actions
        maint_frame = ttk.LabelFrame(frame, text="Maintenance", style='Group.TLabelframe')
        maint_frame.pack(fill=tk.X, pady=(0, 10))
        cleanup_btn = ttk.Button(maint_frame, text="Cleanup data", command=self.cleanup_data)
        cleanup_btn.grid(row=0, column=0, sticky=tk.W, padx=6, pady=6)
        config_reset_btn = ttk.Button(maint_frame, text="Configuration reset", command=self.config_reset)
        config_reset_btn.grid(row=0, column=1, sticky=tk.W, padx=6, pady=6)
        factory_reset_btn = ttk.Button(maint_frame, text="Factory reset", command=self.factory_reset)
        factory_reset_btn.grid(row=0, column=2, sticky=tk.W, padx=6, pady=6)

    def refresh_model_lists(self):
        """Scan ./models and populate SCRFD and Recognition comboboxes."""
        models_dir = os.path.join(os.getcwd(), 'models')
        files = []
        try:
            if os.path.isdir(models_dir):
                files = os.listdir(models_dir)
        except Exception:
            files = []
        scrfd_files = [f for f in files if f.lower().startswith('scrfd') and f.lower().endswith(('.onnx', '.pt'))]
        recog_files = [f for f in files if ('edgeface' in f.lower() or f.lower().startswith('edgeface')) and f.lower().endswith(('.onnx', '.pt'))]
        # update comboboxes on main thread
        try:
            self.scrfd_model_combo['values'] = scrfd_files
            self.recognition_model_combo['values'] = recog_files
            if scrfd_files and (not self.scrfd_model_path_var.get() or self.scrfd_model_path_var.get() not in scrfd_files):
                self.scrfd_model_path_var.set(scrfd_files[0])
            if recog_files and (not self.recognition_model_path_var.get() or self.recognition_model_path_var.get() not in recog_files):
                self.recognition_model_path_var.set(recog_files[0])
        except Exception:
            pass

    def _on_detection_model_change(self, event=None):
        """Enable SCRFD combobox only when detection model is 'scrfd'."""
        try:
            sel = self.detection_model_var.get().strip().lower()
            if sel == 'scrfd':
                self.scrfd_model_combo.config(state='normal')
            else:
                # disable scrfd selection when mtcnn chosen
                try:
                    self.scrfd_model_combo.config(state='disabled')
                except Exception:
                    pass
        except Exception:
            pass

    def remove_selected_user(self):
        user_name = self.user_combo_var.get()
        if not user_name:
            return
        rep_file = os.path.join("db_embeddings", f"{user_name}_embeddings.npz")
        if os.path.exists(rep_file):
            os.remove(rep_file)
        users = list(self.user_combo['values'])
        if user_name in users:
            users.remove(user_name)
            self.user_combo['values'] = users
            self.user_combo_var.set("")
        if user_name in self.face_recognition.db_embeddings:
            del self.face_recognition.db_embeddings[user_name]

    def cleanup_data(self):
        pass

    def config_reset(self):
        pass

    def factory_reset(self):
        pass

    def update(self):
        # If we're actively fetching/playing remote output, don't overwrite the canvas with camera frames
        if getattr(self, 'is_fetching_output', False):
            # schedule next update but skip drawing
            self.window.after(15, self.update)
            return

        self.frame_count += 1
        ret, frame = self.vid.read()
        if ret:
            if self.frame_count % 10 == 0:
                current_time = time.time()
                self.fps_display = 10 / (current_time - self.display_start_time)
                self.display_start_time = current_time
            annotated_frame = frame.copy()
            results = []
            if self.mode == "recognition":
                bboxes, faces = self.face_detection.detect_faces(frame)
                if faces is None:
                    faces = []
                for i, face in enumerate(faces):
                    try:
                        user_name, confidence = self.face_recognition.recognition(face)
                    except Exception:
                        user_name, confidence = "Unknown", 0.0
                    results.append((user_name, confidence))
                    if i < len(bboxes):
                        x1, y1, x2, y2, _ = bboxes[i]
                        color = (0, 255, 0) if user_name != "Unknown" else (0, 0, 255)
                        cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                        label = f"{user_name}: {confidence:.2f}"
                        cv2.putText(annotated_frame, label, (int(x1), int(y1) - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                cv2.putText(annotated_frame, f"RECOGNITION MODE | FPS: {self.fps_display:.1f} | Faces: {len(results)}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            elif self.mode == "registration":
                bboxes, faces = self.face_detection.detect_faces(frame)
                if faces is None:
                    faces = []
                cv2.putText(annotated_frame, f"REGISTRATION MODE | User: {self.registration_name} | Captures: {self.registration_captures}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                face = None
                bbox = None
                if len(faces):
                    if len(faces) > 1:
                        largest_idx = max(range(len(faces)),
                                          key=lambda i: (bboxes[i][2] - bboxes[i][0]) *
                                                          (bboxes[i][3] - bboxes[i][1]))
                        face = faces[largest_idx]
                        bbox = bboxes[largest_idx]
                    else:
                        face = faces[0]
                        bbox = bboxes[0]
                    x1, y1, x2, y2, _ = bbox
                    cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                if self.is_capturing:
                    # collect aligned face in-memory (no file writes)
                    if len(faces) and face is not None:
                        try:
                            # prefer PIL.Image if available
                            if hasattr(face, 'save'):
                                pil_face = face
                            elif hasattr(face, 'permute'):
                                face_np = face.permute(1, 2, 0).numpy()
                                face_np = (face_np * 255).astype(np.uint8)
                                pil_face = Image.fromarray(face_np)
                            elif isinstance(face, np.ndarray):
                                # assume BGR from cv2 -> convert to RGB
                                try:
                                    pil_face = Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
                                except Exception:
                                    pil_face = Image.fromarray(face)
                            else:
                                pil_face = face
                            self._registration_faces.append(pil_face)
                            self.registration_captures += 1
                        except Exception as e:
                            print(f"Warning: Failed to append captured face: {e}")

            rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb_frame)
            imgtk = ImageTk.PhotoImage(image=img)
            self.canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)
            self.canvas.imgtk = imgtk
        self.window.after(15, self.update)

    def on_closing(self):
        self.vid.release()
        self.window.destroy()

    def apply_model_settings(self):
        """Apply detection and recognition model settings and reinitialize components."""
        det_model = self.detection_model_var.get()
        scrfd_path = os.path.join('models', self.scrfd_model_path_var.get().strip())
        recog_path = os.path.join('models', self.recognition_model_path_var.get().strip())
        self.settings_msg_var.set("")
        try:
            if det_model == 'scrfd':
                if not scrfd_path:
                    raise ValueError('SCRFD model path is required for scrfd detector')
                self.face_detection = FaceDetection(detector_type='scrfd', model_path=scrfd_path)
            else:
                self.face_detection = FaceDetection(detector_type='mtcnn')
        except Exception as e:
            self.settings_msg_var.set(f"Failed to initialize detector: {e}")
            return
        try:
            if recog_path:
                self.face_recognition = FaceRecognition(model_path=recog_path)
            else:
                self.face_recognition = FaceRecognition(model_path=self.recognition_model_path_var.get())
        except Exception as e:
            self.settings_msg_var.set(f"Failed to initialize recognizer: {e}")
            return
        try:
            self.recognition_helper = FaceRecognitionHelper(self.face_recognition, self.face_detection)
            # try to load embeddings if present
            try:
                self.face_recognition.load_all_embeddings()
            except Exception:
                pass
            self.settings_msg_var.set("Models applied successfully")
        except Exception as e:
            self.settings_msg_var.set(f"Failed to create helper: {e}")

    def export_db_bin(self):
        """Export all in-memory DB embeddings to binary files in db_embeddings/"""
        try:
            os.makedirs("db_embeddings", exist_ok=True)
            # override=True to ensure fresh bin files
            self.face_recognition.save_all_embeddings(output_dir="db_embeddings", type="bin", override=True)
            self.settings_msg_var.set("Exported DB to bin files in db_embeddings/")
            ip = self.device_ip_var.get().strip()
            user = self.device_user_var.get().strip()
            if not ip:
                self.window.after(0, lambda: self.device_status_var.set("IP address is required to copy recorded file"))
                return
            # ensure remote data dir
            self.window.after(0, lambda: self.device_status_var.set("Copying input.mp4 to device..."))
            mkdir_cmd = ["scp", "db_embeddings/*.bin", f"{user}@{ip}:data/users"]
            subprocess.run(mkdir_cmd)
        except Exception as e:
            self.settings_msg_var.set(f"Export failed: {e}")

    def create_devices_tab(self):
        # Devices tab layout — mirror Recognition tab style for consistency
        frame = ttk.Frame(self.devices_tab)
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Device connection (top)
        conn_frame = ttk.LabelFrame(frame, text="Device", style='Group.TLabelframe')
        conn_frame.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(conn_frame, text="IP:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.device_ip_var = tk.StringVar(value="169.254.3.6")
        self.device_ip_entry = ttk.Entry(conn_frame, textvariable=self.device_ip_var, width=15)
        self.device_ip_entry.grid(row=0, column=1, sticky=tk.W, pady=2)

        ttk.Label(conn_frame, text="User:").grid(row=0, column=2, sticky=tk.W, pady=2, padx=(10,0))
        self.device_user_var = tk.StringVar(value="root")
        self.device_user_entry = ttk.Entry(conn_frame, textvariable=self.device_user_var, width=10)
        self.device_user_entry.grid(row=0, column=3, sticky=tk.W, pady=2)

        ttk.Label(conn_frame, text="Mode:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.device_mode_var = tk.StringVar(value="image")
        self.device_mode_combo = ttk.Combobox(conn_frame, textvariable=self.device_mode_var, values=["image", "video"], width=12)
        self.device_mode_combo.grid(row=1, column=1, sticky=tk.W, pady=2)

        # Input selection (remote ~/data)
        input_frame = ttk.LabelFrame(frame, text="Input (remote ~/data)", style='Group.TLabelframe')
        input_frame.pack(fill=tk.X, pady=(6, 8))
        self.device_input_var = tk.StringVar(value="")
        self.device_input_combo = ttk.Combobox(input_frame, textvariable=self.device_input_var, values=[], width=30)
        self.device_input_combo.grid(row=0, column=0, sticky=tk.W, padx=(6,6), pady=6)
        refresh_btn = ttk.Button(input_frame, text="Refresh", command=self.refresh_device_data_list)
        refresh_btn.grid(row=0, column=1, sticky=tk.W, padx=(6,6), pady=6)

        # Actions (capture / record / export)
        actions_frame = ttk.Frame(frame)
        actions_frame.pack(fill=tk.X, pady=(4,8))
        self.capture_btn = ttk.Button(actions_frame, text="Capture (image)", command=self._thread_capture)
        self.capture_btn.pack(side=tk.LEFT, padx=(0, 10))
        self.record_btn = ttk.Button(actions_frame, text="Start Record", command=self.toggle_record)
        self.record_btn.pack(side=tk.LEFT, padx=(0, 10))
        self.export_bin_btn = ttk.Button(actions_frame, text="Export DB (bin)", command=self.export_db_bin)
        self.export_bin_btn.pack(side=tk.LEFT)

        # status
        self.device_status_var = tk.StringVar(value="")
        self.device_status_label = ttk.Label(frame, textvariable=self.device_status_var, foreground="green")
        self.device_status_label.pack(anchor=tk.W, pady=(6,0))

        # device output (text) - avoid AttributeError when run tries to set it
        self.device_output_var = tk.StringVar(value="")
        self.device_output_label = ttk.Label(frame, textvariable=self.device_output_var, foreground="black")
        self.device_output_label.pack(anchor=tk.W, pady=(2,6))

        # Fetch & show output button (pull output.jpg or output.mp4 from remote ~/data and display)
        fetch_frame = ttk.Frame(frame)
        fetch_frame.pack(fill=tk.X, pady=(2,6))
        self.fetch_output_btn = ttk.Button(fetch_frame, text="Start Fetch", command=self._toggle_fetch_output)
        self.fetch_output_btn.pack(side=tk.LEFT)

        # Run button at bottom center
        run_frame = ttk.Frame(frame)
        run_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=(8,6))
        self.run_btn = ttk.Button(run_frame, text="Run", command=self._thread_run_app)
        self.run_btn.pack(anchor=tk.CENTER)

    def run_app_on_device(self):
        """Run './app' on the remote device via ssh and show status/output."""
        ip = self.device_ip_var.get().strip()
        user = self.device_user_var.get().strip()
        if not ip:
            self.window.after(0, lambda: self.device_status_var.set("IP address is required"))
            return
        cmd = ["ssh", f"{user}@{ip}", f"export LD_LIBRARY_PATH=/home/root/sharedLibs; ./app --input data/{self.device_input_var.get().strip()}"]
        self.window.after(0, lambda: self.device_status_var.set(f"Running ./app on {ip}..."))
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res.returncode != 0:
                msg = res.stderr.strip() or f"Exit {res.returncode}"
                self.window.after(0, lambda: self.device_status_var.set(f"Remote run failed: {msg}"))
            else:
                out = res.stdout.strip()
                short = out.splitlines()[:5]
                display = short[0] if short else "(no output)"
                self.window.after(0, lambda d=display: self.device_status_var.set(f"Remote run finished: {d}"))
                # also set device_output_var to full stdout for convenience
                try:
                    self.window.after(0, lambda: self.device_output_var.set(res.stdout))
                except Exception:
                    pass
        except Exception as e:
            self.window.after(0, lambda: self.device_status_var.set(f"Run error: {e}"))

    def _thread_run_app(self):
        t = threading.Thread(target=self.run_app_on_device)
        t.daemon = True
        t.start()

    def _toggle_fetch_output(self):
        """Start or stop continuous fetching/showing of remote output."""
        if not getattr(self, 'is_fetching_output', False):
            # start
            self.is_fetching_output = True
            try:
                self.fetch_output_btn.config(text="Stop Fetch")
            except Exception:
                pass
            self._stop_output_playback = False
            t = threading.Thread(target=self._fetch_output_loop)
            t.daemon = True
            t.start()
        else:
            # stop
            self.is_fetching_output = False
            try:
                self.fetch_output_btn.config(text="Start Fetch")
            except Exception:
                pass
            # signal playback loop to stop
            try:
                self._stop_output_playback = True
            except Exception:
                pass
            self.window.after(0, lambda: self.device_status_var.set("Stopped fetching output"))

    def _fetch_output_loop(self):
        """Continuously fetch and display output while self.is_fetching_output is True."""
        interval = 1.0
        while getattr(self, 'is_fetching_output', False):
            ip = self.device_ip_var.get().strip()
            user = self.device_user_var.get().strip()
            if not ip:
                self.window.after(0, lambda: self.device_status_var.set("IP address is required"))
                break
            remote_files = ["output.jpg", "output.png", "output.mp4"]
            local_dir = os.path.abspath("device_outputs")
            os.makedirs(local_dir, exist_ok=True)
            found = None
            for rf in remote_files:
                local_path = os.path.join(local_dir, rf)
                scp_cmd = ["scp", f"{user}@{ip}:~/{rf}", local_path]
                try:
                    res = subprocess.run(scp_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    if res.returncode == 0:
                        found = local_path
                        break
                except Exception:
                    pass
            if not found:
                self.window.after(0, lambda: self.device_status_var.set("No output file found on device (tried output.jpg/png/mp4)"))
                time.sleep(interval)
                continue
            ext = os.path.splitext(found)[1].lower()
            if self.device_mode_var.get().strip() == "image":
                try:

                    found = os.path.join(local_dir, "output.jpg")
                    img = Image.open(found).convert('RGB')
                    canvas_w = int(self.canvas['width'])
                    canvas_h = int(self.canvas['height'])
                    img.thumbnail((canvas_w, canvas_h), Image.LANCZOS)
                    imgtk = ImageTk.PhotoImage(img)
                    def _update():
                        self.canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)
                        self.canvas.imgtk = imgtk
                        self.device_status_var.set(f"Displayed {os.path.basename(found)}")
                    self.window.after(0, _update)
                except Exception as e:
                    self.window.after(0, lambda: self.device_status_var.set(f"Failed to open image: {e}"))
                # keep showing image until next fetch; respect stop flag
                # short sleep to avoid tight loop
                for _ in range(int(max(1, interval * 10))):
                    if not getattr(self, 'is_fetching_output', False):
                        break
                    time.sleep(0.1)
                continue
            elif self.device_mode_var.get().strip() == "video":
                try:
                    scp_cmd = ["scp", f"{user}@{ip}:~/output.mp4", local_dir]
                    subprocess.run(scp_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    found = os.path.join(local_dir, "output.mp4")
                    # play video here and allow stopping via self._stop_output_playback or is_fetching_output
                    try:
                        self._stop_output_playback = False
                    except Exception:
                        self._stop_output_playback = False
                    cap = cv2.VideoCapture(found)
                    if not cap.isOpened():
                        self.window.after(0, lambda: self.device_status_var.set("Failed to open video"))
                        time.sleep(interval)
                        continue
                    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                    while cap.isOpened() and getattr(self, 'is_fetching_output', False) and not getattr(self, '_stop_output_playback', False):
                        ret, frame = cap.read()
                        if not ret:
                            break
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img = Image.fromarray(rgb)
                        canvas_w = int(self.canvas['width'])
                        canvas_h = int(self.canvas['height'])
                        img.thumbnail((canvas_w, canvas_h), Image.LANCZOS)
                        imgtk = ImageTk.PhotoImage(img)
                        try:
                            # update canvas
                            self.window.after(0, lambda im=imgtk: setattr(self.canvas, 'imgtk', im))
                            self.window.after(0, lambda im=imgtk: self.canvas.create_image(0, 0, anchor=tk.NW, image=im))
                        except Exception:
                            pass
                        time.sleep(1.0 / max(fps, 1.0))
                    try:
                        cap.release()
                    except Exception:
                        pass
                    self.window.after(0, lambda: self.device_status_var.set(f"Finished playing {os.path.basename(found)}"))
                except Exception as e:
                    self.window.after(0, lambda: self.device_status_var.set(f"Video playback error: {e}"))
                # after video, continue loop (will fetch again) unless stopped
                time.sleep(0.2)
                continue
            else:
                self.window.after(0, lambda: self.device_status_var.set(f"Unsupported output file: {found}"))
                time.sleep(interval)
                continue

    def fetch_and_show_output(self):
        """SCP output.jpg or output.mp4 from remote ~/data to local and display on canvas."""
        ip = self.device_ip_var.get().strip()
        user = self.device_user_var.get().strip()
        if not ip:
            self.window.after(0, lambda: self.device_status_var.set("IP address is required"))
            return
        # try image then video
        remote_files = ["output.jpg", "output.png", "output.mp4"]
        local_dir = os.path.abspath("device_inputs")
        os.makedirs(local_dir, exist_ok=True)
        found = None
        for rf in remote_files:
            local_path = os.path.join(local_dir, rf)
            scp_cmd = ["scp", f"{user}@{ip}:~/{rf}", local_path]
            try:
                res = subprocess.run(scp_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                if res.returncode == 0:
                    found = local_path
                    break
            except Exception:
                pass
        if not found:
            self.window.after(0, lambda: self.device_status_var.set("No output file found on device (tried output.jpg/png/mp4)"))
            return
        # display
        ext = os.path.splitext(found)[1].lower()
        if ext in ('.jpg', '.jpeg', '.png'):
            try:
                img = Image.open(found).convert('RGB')
                # resize to canvas size while preserving aspect
                canvas_w = int(self.canvas['width'])
                canvas_h = int(self.canvas['height'])
                img.thumbnail((canvas_w, canvas_h), Image.LANCZOS)
                imgtk = ImageTk.PhotoImage(img)
                def _update():
                    self.canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)
                    self.canvas.imgtk = imgtk
                    self.device_status_var.set(f"Displayed {os.path.basename(found)}")
                self.window.after(0, _update)
            except Exception as e:
                self.window.after(0, lambda: self.device_status_var.set(f"Failed to open image: {e}"))
        elif ext == '.mp4':
            # play video on canvas in background thread
            try:
                # stop any existing playback
                try:
                    self._stop_output_playback = True
                except Exception:
                    pass
                self._stop_output_playback = False
                cap = cv2.VideoCapture(found)
                if not cap.isOpened():
                    self.window.after(0, lambda: self.device_status_var.set("Failed to open video"))
                    return
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                def _play():
                    while not getattr(self, '_stop_output_playback', False):
                        ret, frame = cap.read()
                        if not ret:
                            break
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img = Image.fromarray(rgb)
                        canvas_w = int(self.canvas['width'])
                        canvas_h = int(self.canvas['height'])
                        img.thumbnail((canvas_w, canvas_h), Image.LANCZOS)
                        imgtk = ImageTk.PhotoImage(img)
                        try:
                            self.window.after(0, lambda im=imgtk: setattr(self.canvas, 'imgtk', im))
                            self.window.after(0, lambda im=imgtk: self.canvas.create_image(0, 0, anchor=tk.NW, image=im))
                        except Exception:
                            pass
                        time.sleep(1.0 / max(fps, 1.0))
                    try:
                        cap.release()
                    except Exception:
                        pass
                    self.window.after(0, lambda: self.device_status_var.set(f"Finished playing {os.path.basename(found)}"))
                t = threading.Thread(target=_play)
                t.daemon = True
                t.start()
            except Exception as e:
                self.window.after(0, lambda: self.device_status_var.set(f"Video playback error: {e}"))
        else:
            self.window.after(0, lambda: self.device_status_var.set(f"Unsupported output file: {found}"))

    def _browse_device_input(self):
        # no longer used (input selection is remote). Keep as no-op to avoid breakage.
        return

    def _thread_copy_to_device(self):
        # removed: Copy DB functionality now handled elsewhere. No-op.
        return

    def _thread_run_on_device(self):
        # removed remote command UI; no-op
        return

    def _thread_fetch_output(self):
        # removed fetch output button; no-op
        return

    def copy_to_device(self):
        # removed: copy_to_device replaced by capture/record actions which directly scp to remote ~/data
        return

    def run_on_device(self):
        # removed remote run support (no remote command UI)
        return

    def fetch_output(self):
        # fetching remote output no longer part of Devices tab flow
        return

    # --- New helpers for device integration ---
    def refresh_device_data_list(self):
        t = threading.Thread(target=self.list_remote_data)
        t.daemon = True
        t.start()

    def list_remote_data(self):
        """List files in remote ~/data and populate the combobox."""
        ip = self.device_ip_var.get().strip()
        user = self.device_user_var.get().strip()
        if not ip:
            self.window.after(0, lambda: self.device_status_var.set("IP address is required"))
            return
        cmd = ["ssh", f"{user}@{ip}", "ls -1 ~/data || true"]
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res.returncode != 0 and not res.stdout:
                # still try to parse stdout
                self.window.after(0, lambda: self.device_status_var.set(f"List failed: {res.stderr}"))
            files = [l.strip() for l in res.stdout.splitlines() if l.strip()]
            # update combobox values on main thread
            def _update():
                self.device_input_combo['values'] = files
                if files:
                    self.device_input_var.set(files[0])
                self.device_status_var.set(f"Found {len(files)} files on device")
            self.window.after(0, _update)
        except Exception as e:
            self.window.after(0, lambda: self.device_status_var.set(f"List error: {e}"))

    def _thread_capture(self):
        t = threading.Thread(target=self.capture_current_frame)
        t.daemon = True
        t.start()

    def toggle_record(self):
        """Start or stop continuous recording. Acts like Start/Stop button in Registration."""
        if not getattr(self, 'is_recording', False):
            # start recording
            self.is_recording = True
            try:
                self.record_btn.config(text="Stop Record")
            except Exception:
                pass
            try:
                self.capture_btn.config(state='disabled')
            except Exception:
                pass
            t = threading.Thread(target=self._record_loop)
            t.daemon = True
            t.start()
        else:
            # stop recording: the loop will observe flag and finish
            self.is_recording = False
            try:
                self.record_btn.config(text="Start Record")
            except Exception:
                pass
            try:
                self.capture_btn.config(state='normal')
            except Exception:
                pass

    def _record_loop(self):
        """Record frames until self.is_recording becomes False, then SCP the file to remote ~/data."""
        duration_label = ""
        fps = self.vid.get(cv2.CAP_PROP_FPS) or 20.0
        width = int(self.vid.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(self.vid.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        local_dir = os.path.abspath("device_inputs")
        os.makedirs(local_dir, exist_ok=True)
        local_path = os.path.join(local_dir, "input.mp4")
        out = cv2.VideoWriter(local_path, fourcc, fps, (width, height))
        self.window.after(0, lambda: self.device_status_var.set("Recording..."))
        try:
            while getattr(self, 'is_recording', False):
                ret, frame = self.vid.read()
                if not ret:
                    break
                out.write(frame)
                # sleep a tiny bit to avoid maxing CPU; frame pacing via fps
                time.sleep(1.0 / max(fps, 1.0))
        finally:
            try:
                out.release()
            except Exception:
                pass
        # after stopping, copy to remote
        ip = self.device_ip_var.get().strip()
        user = self.device_user_var.get().strip()
        if not ip:
            self.window.after(0, lambda: self.device_status_var.set("IP address is required to copy recorded file"))
            return
        # ensure remote data dir
        self.window.after(0, lambda: self.device_status_var.set("Copying input.mp4 to device..."))
        mkdir_cmd = ["ssh", f"{user}@{ip}", "mkdir -p ~/data"]
        subprocess.run(mkdir_cmd)
        scp_cmd = ["scp", local_path, f"{user}@{ip}:~/data/"]
        try:
            res = subprocess.run(scp_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res.returncode != 0:
                self.window.after(0, lambda: self.device_status_var.set(f"scp failed: {res.stderr}"))
                return
            self.window.after(0, lambda: self.device_status_var.set("Recorded and copied input.mp4"))
        except Exception as e:
            self.window.after(0, lambda: self.device_status_var.set(f"Copy error: {e}"))

    def capture_current_frame(self):
        """Capture the current camera frame to input.jpg and scp to remote ~/data"""
        ip = self.device_ip_var.get().strip()
        user = self.device_user_var.get().strip()
        if not ip:
            self.window.after(0, lambda: self.device_status_var.set("IP address is required"))
            return
        ret, frame = self.vid.read()
        if not ret:
            self.window.after(0, lambda: self.device_status_var.set("Failed to read frame"))
            return
        local_dir = os.path.abspath("device_inputs")
        os.makedirs(local_dir, exist_ok=True)
        local_path = os.path.join(local_dir, "input.jpg")
        # frame is BGR
        try:
            cv2.imwrite(local_path, frame)
        except Exception as e:
            self.window.after(0, lambda: self.device_status_var.set(f"Save failed: {e}"))
            return
        # ensure remote data dir
        mkdir_cmd = ["ssh", f"{user}@{ip}", "mkdir -p ~/data"]
        subprocess.run(mkdir_cmd)
        scp_cmd = ["scp", local_path, f"{user}@{ip}:~/data/"]
        self.window.after(0, lambda: self.device_status_var.set("Copying input.jpg to device..."))
        try:
            res = subprocess.run(scp_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res.returncode != 0:
                self.window.after(0, lambda: self.device_status_var.set(f"scp failed: {res.stderr}"))
                return
            self.window.after(0, lambda: self.device_status_var.set("Captured and copied input.jpg"))
        except Exception as e:
            self.window.after(0, lambda: self.device_status_var.set(f"Copy error: {e}"))

if __name__ == '__main__':
    root = tk.Tk()
    app = CameraApp(root, 'Camera GUI')

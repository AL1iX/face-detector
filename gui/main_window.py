"""
Main Window - Main application window with all panels
"""
import tkinter as tk
from tkinter import ttk, messagebox
import threading
import time
import logging
from typing import Optional
import cv2
import numpy as np
from queue import Queue, Empty
from insightface.app import FaceAnalysis
from face_detector import FaceDetector
from face_database import FaceDatabase
from emotion_analyzer import EmotionAnalyzer
from .video_panel import VideoPanel
from .control_panel import ControlPanel
from .face_database_panel import FaceDatabasePanel
from .statistics_panel import StatisticsPanel
from .settings_dialog import SettingsDialog
from .styles import ModernStyles
from statistics import StatisticsLogger
from video_recorder import VideoRecorder
from config_manager import ConfigManager

logger = logging.getLogger(__name__)


class MainWindow:
    """Main application window"""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Face Detector - Real-time Recognition")
        self.root.geometry("1400x900")
        
        # Apply modern styles
        self.style = ModernStyles.apply_theme(self.root)
        
        # Application state
        self.is_running = False
        self.cam_thread: Optional[threading.Thread] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.insight_app: Optional[FaceAnalysis] = None
        self.face_detector: Optional[FaceDetector] = None
        self.face_database: Optional[FaceDatabase] = None
        self.emotion_analyzer: Optional[EmotionAnalyzer] = None
        self.statistics_logger: Optional[StatisticsLogger] = None
        self.video_recorder: Optional[VideoRecorder] = None
        self.config_manager = ConfigManager()
        
        # FPS tracking
        self.fps_counter = 0
        self.fps_last_time = time.perf_counter()
        self.current_fps = 0.0
        self.processing_fps = 0.0
        self.processing_times = []
        
        # Frame queue for thread-safe frame passing
        self.frame_queue = Queue(maxsize=3)  # Max 3 frames to prevent lag
        self.processed_frame_queue = Queue(maxsize=2)  # Max 2 processed frames
        
        # Threading control
        self.processing_thread: Optional[threading.Thread] = None
        self.gui_update_pending = False
        
        # Target FPS
        self.target_fps = 30.0
        self.frame_time_target = 1.0 / self.target_fps
        
        # Create UI
        self._create_ui()
        
        # Initialize models (in background)
        self._init_models()
        
        # Handle window close
        self.root.protocol("WM_DELETE_WINDOW", self._on_closing)
    
    def _create_ui(self):
        """Create the user interface"""
        # Main container with modern padding
        main_container = ttk.Frame(self.root, padding=15)
        main_container.pack(fill=tk.BOTH, expand=True)
        
        # Control panel at top
        self.control_panel = ControlPanel(
            main_container,
            on_start=self.start_detection,
            on_stop=self.stop_detection,
            on_settings=self.show_settings,
            on_record_start=self.start_recording,
            on_record_stop=self.stop_recording
        )
        self.control_panel.pack(fill=tk.X, pady=(0, 15))
        
        # Create horizontal paned window for video and database
        paned = ttk.PanedWindow(main_container, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)
        
        # Video panel (main area)
        video_container = ttk.Frame(paned)
        self.video_panel = VideoPanel(video_container, width=1280, height=720)
        self.video_panel.pack(fill=tk.BOTH, expand=True)
        paned.add(video_container, weight=3)
        
        # Face database panel (right side)
        self.face_db_panel = None  # Will be created after models load
        paned.add(ttk.Frame(paned), weight=1)  # Placeholder
        
        self.paned = paned
        
        # Status bar at bottom with FPS display
        status_frame = ttk.Frame(main_container)
        status_frame.pack(fill=tk.X, pady=(15, 0))
        
        self.status_bar = ttk.Label(
            status_frame,
            text="Ready",
            relief=tk.SUNKEN,
            anchor=tk.W,
            padding=8,
            font=('Segoe UI', 9)
        )
        self.status_bar.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        # FPS display
        self.fps_label = ttk.Label(
            status_frame,
            text="FPS: --",
            relief=tk.SUNKEN,
            anchor=tk.E,
            padding=(8, 8, 15, 8),
            font=('Segoe UI', 9, 'bold'),
            foreground=ModernStyles.COLORS['text_secondary']
        )
        self.fps_label.pack(side=tk.RIGHT)
    
    def _init_models(self):
        """Initialize InsightFace models in background thread"""
        def init():
            try:
                self.update_status("Loading InsightFace models...")
                
                try:
                    self.insight_app = FaceAnalysis(
                        name="buffalo_l",
                        providers=["CPUExecutionProvider"],
                    )
                    self.insight_app.prepare(ctx_id=-1, det_size=(640, 640))
                except Exception as e:
                    logger.error(f"Failed to initialize InsightFace: {e}")
                    self.update_status(f"Error initializing InsightFace: {str(e)}")
                    messagebox.showerror("Error", f"Failed to initialize InsightFace: {e}")
                    return
                
                # Initialize emotion analyzer
                try:
                    self.emotion_analyzer = EmotionAnalyzer()
                except Exception as e:
                    logger.warning(f"Failed to initialize emotion analyzer: {e}")
                    self.emotion_analyzer = None
                
                try:
                    self.face_detector = FaceDetector(
                        insight_app=self.insight_app,
                        min_detection_confidence=0.5,
                        enable_landmarks=True,
                        emotion_analyzer=self.emotion_analyzer
                    )
                except Exception as e:
                    logger.error(f"Failed to initialize face detector: {e}")
                    self.update_status(f"Error initializing face detector: {str(e)}")
                    return
                
                try:
                    self.face_database = FaceDatabase(
                        insight_app=self.insight_app,
                        tolerance=0.4
                    )
                except Exception as e:
                    logger.error(f"Failed to initialize face database: {e}")
                    self.face_database = None
                
                # Load known faces
                if self.face_database:
                    try:
                        import os
                        known_faces_dir = "data/known_faces"
                        os.makedirs(known_faces_dir, exist_ok=True)
                        self.face_database.load_known_faces(known_faces_dir)
                    except Exception as e:
                        logger.warning(f"Failed to load known faces: {e}")
                
                # Initialize statistics logger
                try:
                    self.statistics_logger = StatisticsLogger()
                except Exception as e:
                    logger.warning(f"Failed to initialize statistics logger: {e}")
                    self.statistics_logger = None
                
                # Initialize video recorder
                try:
                    self.video_recorder = VideoRecorder()
                except Exception as e:
                    logger.warning(f"Failed to initialize video recorder: {e}")
                    self.video_recorder = None
                
                # Create face database panel and statistics panel
                self.root.after_idle(self._create_additional_panels)
                
                self.update_status("Models loaded successfully")
                logger.info("Models initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize models: {e}", exc_info=True)
                self.update_status(f"Error: {str(e)}")
                self.root.after_idle(lambda: messagebox.showerror("Error", f"Failed to initialize models: {e}"))
        
        threading.Thread(target=init, daemon=True).start()
    
    def start_detection(self):
        """Start face detection"""
        if self.is_running:
            return
        
        if not self.face_detector or not self.insight_app:
            messagebox.showwarning("Warning", "Models are still loading. Please wait.")
            return
        
        # Initialize camera with better error handling
        camera_indices = [0, 1, 2]
        camera_found = False
        last_error = None
        
        for camera_id in camera_indices:
            try:
                # Try DirectShow first on Windows
                try:
                    self.cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
                except:
                    self.cap = cv2.VideoCapture(camera_id)
                
                if not self.cap.isOpened():
                    if self.cap:
                        self.cap.release()
                        self.cap = None
                    continue
                
                # Test frame
                ret, frame = self.cap.read()
                if ret and frame is not None and frame.size > 0:
                    try:
                        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    except:
                        pass  # Some cameras don't support these settings
                    
                    camera_found = True
                    logger.info(f"Camera {camera_id} opened successfully")
                    break
                else:
                    if self.cap:
                        self.cap.release()
                        self.cap = None
            except Exception as e:
                last_error = str(e)
                logger.warning(f"Failed to open camera {camera_id}: {e}")
                if self.cap:
                    try:
                        self.cap.release()
                    except:
                        pass
                    self.cap = None
        
        if not camera_found:
            error_msg = f"Could not open any camera."
            if last_error:
                error_msg += f"\nLast error: {last_error}"
            error_msg += "\nPlease check your camera connection."
            messagebox.showerror("Error", error_msg)
            return
        
        self.is_running = True
        self.control_panel.set_running(True)
        
        # Clear queues
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except Empty:
                break
        while not self.processed_frame_queue.empty():
            try:
                self.processed_frame_queue.get_nowait()
            except Empty:
                break
        
        # Start video capture thread
        self.cam_thread = threading.Thread(target=self._video_capture_loop, daemon=True)
        self.cam_thread.start()
        
        # Start processing thread
        self.processing_thread = threading.Thread(target=self._frame_processing_loop, daemon=True)
        self.processing_thread.start()
        
        # Start GUI update loop
        self.gui_update_pending = True
        self._schedule_gui_update()
        
        logger.info("Face detection started")
    
    def stop_detection(self):
        """Stop face detection"""
        if not self.is_running:
            return
        
        self.is_running = False
        
        # Wait for threads to finish
        if self.cam_thread and self.cam_thread.is_alive():
            self.cam_thread.join(timeout=1.0)
        
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join(timeout=1.0)
        
        # Release camera
        if self.cap:
            self.cap.release()
            self.cap = None
        
        # Clear queues
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except Empty:
                break
        while not self.processed_frame_queue.empty():
            try:
                self.processed_frame_queue.get_nowait()
            except Empty:
                break
        
        # Stop GUI updates
        self.gui_update_pending = False
        
        self.control_panel.set_running(False)
        self.video_panel.clear()
        self.update_status("Detection stopped")
        self.update_fps(0.0)
        
        logger.info("Face detection stopped")
    
    def _video_capture_loop(self):
        """Video capture loop - captures frames and puts them in queue"""
        self.fps_last_time = time.perf_counter()
        consecutive_errors = 0
        
        while self.is_running and self.cap:
            try:
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    consecutive_errors += 1
                    if consecutive_errors > 10:
                        logger.error("Too many consecutive capture errors")
                        break
                    time.sleep(0.01)
                    continue
                
                consecutive_errors = 0
                
                # Validate frame
                if frame.size == 0:
                    time.sleep(0.01)
                    continue
                
                # Put frame in queue (skip if queue is full to prevent lag)
                try:
                    self.frame_queue.put_nowait(frame.copy())
                except:
                    # Queue full, skip this frame
                    pass
                
                # Precise FPS control
                frame_start = time.perf_counter()
                elapsed = frame_start - self.fps_last_time
                sleep_time = max(0, self.frame_time_target - elapsed)
                if sleep_time > 0:
                    time.sleep(sleep_time)
                
                # Update capture FPS
                current_time = time.perf_counter()
                self.fps_counter += 1
                if self.fps_counter >= 30:
                    elapsed_total = current_time - self.fps_last_time
                    if elapsed_total > 0:
                        self.current_fps = self.fps_counter / elapsed_total
                    self.fps_counter = 0
                    self.fps_last_time = current_time
                else:
                    self.fps_last_time = current_time
                    
            except Exception as e:
                logger.error(f"Error in video capture loop: {e}")
                consecutive_errors += 1
                if consecutive_errors > 10:
                    break
                time.sleep(0.1)
        
        logger.info("Video capture loop ended")
    
    def _frame_processing_loop(self):
        """Frame processing loop - processes frames from queue"""
        while self.is_running:
            try:
                # Get frame from queue with timeout
                frame = self.frame_queue.get(timeout=0.1)
                
                if frame is None:
                    continue
                
                processing_start = time.perf_counter()
                
                # Process frame
                processed_frame, face_results = self.face_detector.process_frame(
                    frame,
                    self.face_database if self.face_database and len(self.face_database.known_face_encodings) > 0 else None,
                    show_landmarks=True,
                    return_face_results=True
                )
                
                # Track processing time
                processing_time = time.perf_counter() - processing_start
                self.processing_times.append(processing_time)
                if len(self.processing_times) > 30:
                    self.processing_times.pop(0)
                
                if len(self.processing_times) > 0:
                    avg_time = sum(self.processing_times) / len(self.processing_times)
                    self.processing_fps = 1.0 / avg_time if avg_time > 0 else 0.0
                
                # Update statistics
                if self.statistics_logger:
                    detected_names = []
                    for face_result in face_results:
                        name = face_result.name
                        detected_names.append(name)
                        self.statistics_logger.log_face_appearance(
                            name=name,
                            confidence=face_result.confidence,
                            age=face_result.age,
                            gender=face_result.gender,
                            emotion=face_result.emotion
                        )
                    
                    # Update current faces and log disappearances
                    self.statistics_logger.update_current_faces(detected_names)
                
                # Record video if enabled
                if self.video_recorder and self.video_recorder.is_active():
                    self.video_recorder.write_frame(processed_frame, face_results)
                
                # Put processed frame in queue for GUI update
                try:
                    # Use processing FPS or fallback to current FPS
                    display_fps = self.processing_fps if self.processing_fps > 0 else self.current_fps
                    self.processed_frame_queue.put_nowait((processed_frame, display_fps))
                except:
                    # Queue full, skip this update
                    pass
                
            except Empty:
                continue
            except Exception as e:
                logger.error(f"Error processing frame: {e}", exc_info=True)
    
    def _schedule_gui_update(self):
        """Schedule GUI update from processed frame queue"""
        if not self.is_running or not self.gui_update_pending:
            return
        
        try:
            # Get processed frame from queue
            processed_frame, fps = self.processed_frame_queue.get_nowait()
            
            # Update video panel
            self.video_panel.update_frame(processed_frame, fps)
            
            # Update FPS display
            self.update_fps(fps)
            
        except Empty:
            pass
        except Exception as e:
            logger.error(f"Error updating GUI: {e}")
        
        # Schedule next update (throttled to ~30 FPS)
        if self.is_running:
            self.root.after(int(1000 / self.target_fps), self._schedule_gui_update)
    
    def _create_additional_panels(self):
        """Create face database and statistics panels after models are loaded"""
        if self.face_database and hasattr(self, 'paned'):
            # Remove placeholder
            for child in self.paned.panes():
                if isinstance(self.paned.nametowidget(child), ttk.Frame):
                    if len(self.paned.nametowidget(child).winfo_children()) == 0:
                        self.paned.forget(child)
                        break
            
            # Create vertical paned window for database and statistics
            right_paned = ttk.PanedWindow(self.paned, orient=tk.VERTICAL)
            
            # Database panel
            db_container = ttk.Frame(right_paned)
            self.face_db_panel = FaceDatabasePanel(
                db_container,
                self.face_database,
                on_capture_request=self._on_capture_request
            )
            self.face_db_panel.pack(fill=tk.BOTH, expand=True)
            right_paned.add(db_container, weight=2)
            
            # Statistics panel
            if self.statistics_logger:
                stats_container = ttk.Frame(right_paned)
                self.stats_panel = StatisticsPanel(stats_container, self.statistics_logger)
                self.stats_panel.pack(fill=tk.BOTH, expand=True)
                right_paned.add(stats_container, weight=1)
            
            self.paned.add(right_paned, weight=1)
    
    def _on_capture_request(self):
        """Handle capture request from database panel"""
        if not self.is_running:
            messagebox.showwarning("Warning", "Please start detection first.")
            return
        
        # Get current frame
        current_frame = self.video_panel.get_current_frame()
        if current_frame is None:
            messagebox.showwarning("Warning", "No frame available.")
            return
        
        # For now, show message - full implementation would require selecting face
        messagebox.showinfo("Info", "Click on a face in the video to capture it. Full implementation coming soon.")
    
    def start_recording(self):
        """Start video recording"""
        if not self.is_running:
            messagebox.showwarning("Warning", "Please start detection first.")
            return
        
        if self.video_recorder:
            self.video_recorder.start_recording(width=1280, height=720, fps=30.0)
            self.update_status("Recording started")
    
    def stop_recording(self):
        """Stop video recording"""
        if self.video_recorder and self.video_recorder.is_active():
            output_path = self.video_recorder.stop_recording()
            self.update_status(f"Recording saved: {output_path}")
            messagebox.showinfo("Recording", f"Video saved to:\n{output_path}")
    
    def show_settings(self):
        """Show settings dialog"""
        def on_settings_saved():
            # Reload configuration and apply changes
            self.config_manager.load_config()
            # Note: Some settings may require restart to take effect
            logger.info("Settings saved, some changes may require restart")
        
        SettingsDialog(self.root, self.config_manager, on_save=on_settings_saved)
    
    def update_status(self, message: str):
        """Update status bar"""
        self.root.after_idle(lambda: self.status_bar.config(text=message))
    
    def update_fps(self, fps: float):
        """Update FPS display"""
        self.current_fps = fps
        self.root.after_idle(lambda: self.fps_label.config(
            text=f"FPS: {fps:.1f}",
            foreground=ModernStyles.COLORS['success'] if fps >= 25 else 
                      ModernStyles.COLORS['warning'] if fps >= 15 else 
                      ModernStyles.COLORS['danger']
        ))
    
    def _on_closing(self):
        """Handle window closing"""
        try:
            self.stop_detection()
        except Exception as e:
            logger.error(f"Error stopping detection: {e}")
        
        # Cleanup resources
        try:
            if self.video_recorder and self.video_recorder.is_active():
                self.video_recorder.stop_recording()
        except Exception as e:
            logger.error(f"Error stopping recording: {e}")
        
        # Release camera
        if self.cap:
            try:
                self.cap.release()
            except:
                pass
            self.cap = None
        
        # Cleanup face mesh if exists
        if self.face_detector and hasattr(self.face_detector, 'face_mesh') and self.face_detector.face_mesh:
            try:
                self.face_detector.face_mesh.close()
            except:
                pass
        
        self.root.destroy()
    
    def run(self):
        """Start the GUI main loop"""
        self.root.mainloop()

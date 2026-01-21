"""
Settings Dialog - Application settings configuration
"""
import tkinter as tk
from tkinter import ttk, messagebox
import logging
from config_manager import ConfigManager

logger = logging.getLogger(__name__)


class SettingsDialog:
    """Settings dialog window"""
    
    def __init__(self, parent, config_manager: ConfigManager, on_save=None):
        """
        Initialize settings dialog
        
        Args:
            parent: Parent window
            config_manager: ConfigManager instance
            on_save: Callback when settings are saved
        """
        self.parent = parent
        self.config_manager = config_manager
        self.on_save = on_save
        
        self.dialog = tk.Toplevel(parent)
        self.dialog.title("Settings")
        self.dialog.geometry("500x600")
        self.dialog.transient(parent)
        self.dialog.grab_set()
        
        # Variables
        self.vars = {}
        
        # Create UI
        self._create_ui()
        
        # Load current settings
        self._load_settings()
        
        # Center dialog
        self.dialog.update_idletasks()
        x = (self.dialog.winfo_screenwidth() // 2) - (self.dialog.winfo_width() // 2)
        y = (self.dialog.winfo_screenheight() // 2) - (self.dialog.winfo_height() // 2)
        self.dialog.geometry(f"+{x}+{y}")
    
    def _create_ui(self):
        """Create the user interface"""
        # Notebook for tabs
        notebook = ttk.Notebook(self.dialog)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Camera tab
        camera_frame = ttk.Frame(notebook, padding=10)
        notebook.add(camera_frame, text="Camera")
        self._create_camera_tab(camera_frame)
        
        # Detection tab
        detection_frame = ttk.Frame(notebook, padding=10)
        notebook.add(detection_frame, text="Detection")
        self._create_detection_tab(detection_frame)
        
        # Recognition tab
        recognition_frame = ttk.Frame(notebook, padding=10)
        notebook.add(recognition_frame, text="Recognition")
        self._create_recognition_tab(recognition_frame)
        
        # Emotion tab
        emotion_frame = ttk.Frame(notebook, padding=10)
        notebook.add(emotion_frame, text="Emotion")
        self._create_emotion_tab(emotion_frame)
        
        # Recording tab
        recording_frame = ttk.Frame(notebook, padding=10)
        notebook.add(recording_frame, text="Recording")
        self._create_recording_tab(recording_frame)
        
        # Buttons
        buttons_frame = ttk.Frame(self.dialog)
        buttons_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Button(
            buttons_frame,
            text="Save",
            command=self._on_save,
            width=15
        ).pack(side=tk.RIGHT, padx=5)
        
        ttk.Button(
            buttons_frame,
            text="Cancel",
            command=self.dialog.destroy,
            width=15
        ).pack(side=tk.RIGHT, padx=5)
        
        ttk.Button(
            buttons_frame,
            text="Reset to Defaults",
            command=self._on_reset,
            width=15
        ).pack(side=tk.LEFT, padx=5)
    
    def _create_camera_tab(self, parent):
        """Create camera settings tab"""
        # Device ID
        ttk.Label(parent, text="Camera Device ID:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.vars['camera.device_id'] = tk.IntVar(value=0)
        ttk.Spinbox(parent, from_=0, to=10, textvariable=self.vars['camera.device_id'], width=10).grid(row=0, column=1, sticky=tk.W, pady=5)
        
        # Width
        ttk.Label(parent, text="Width:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.vars['camera.width'] = tk.IntVar(value=1280)
        ttk.Spinbox(parent, from_=320, to=3840, increment=160, textvariable=self.vars['camera.width'], width=10).grid(row=1, column=1, sticky=tk.W, pady=5)
        
        # Height
        ttk.Label(parent, text="Height:").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.vars['camera.height'] = tk.IntVar(value=720)
        ttk.Spinbox(parent, from_=240, to=2160, increment=120, textvariable=self.vars['camera.height'], width=10).grid(row=2, column=1, sticky=tk.W, pady=5)
        
        # FPS
        ttk.Label(parent, text="FPS:").grid(row=3, column=0, sticky=tk.W, pady=5)
        self.vars['camera.fps'] = tk.IntVar(value=30)
        ttk.Spinbox(parent, from_=15, to=60, increment=5, textvariable=self.vars['camera.fps'], width=10).grid(row=3, column=1, sticky=tk.W, pady=5)
    
    def _create_detection_tab(self, parent):
        """Create detection settings tab"""
        # Min confidence
        ttk.Label(parent, text="Min Detection Confidence:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.vars['detection.min_confidence'] = tk.DoubleVar(value=0.5)
        scale = ttk.Scale(parent, from_=0.1, to=1.0, variable=self.vars['detection.min_confidence'], orient=tk.HORIZONTAL, length=200)
        scale.grid(row=0, column=1, sticky=tk.W, pady=5)
        confidence_label = ttk.Label(parent, text="0.50")
        confidence_label.grid(row=0, column=2, sticky=tk.W, pady=5)
        
        def update_confidence_label(*args):
            confidence_label.config(text=f"{self.vars['detection.min_confidence'].get():.2f}")
        self.vars['detection.min_confidence'].trace('w', update_confidence_label)
        
        # Enable landmarks
        self.vars['detection.enable_landmarks'] = tk.BooleanVar(value=True)
        ttk.Checkbutton(parent, text="Enable Facial Landmarks", variable=self.vars['detection.enable_landmarks']).grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=5)
    
    def _create_recognition_tab(self, parent):
        """Create recognition settings tab"""
        # Tolerance
        ttk.Label(parent, text="Recognition Tolerance:").grid(row=0, column=0, sticky=tk.W, pady=5)
        ttk.Label(parent, text="(Lower = stricter)").grid(row=0, column=1, sticky=tk.W, pady=5)
        
        self.vars['recognition.tolerance'] = tk.DoubleVar(value=0.4)
        scale = ttk.Scale(parent, from_=0.1, to=1.0, variable=self.vars['recognition.tolerance'], orient=tk.HORIZONTAL, length=200)
        scale.grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=5)
        tolerance_label = ttk.Label(parent, text="0.40")
        tolerance_label.grid(row=1, column=2, sticky=tk.W, pady=5)
        
        def update_tolerance_label(*args):
            tolerance_label.config(text=f"{self.vars['recognition.tolerance'].get():.2f}")
        self.vars['recognition.tolerance'].trace('w', update_tolerance_label)
        
        ttk.Label(parent, text="Known Faces Directory:").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.vars['recognition.known_faces_dir'] = tk.StringVar(value="data/known_faces")
        ttk.Entry(parent, textvariable=self.vars['recognition.known_faces_dir'], width=30).grid(row=2, column=1, columnspan=2, sticky=tk.W, pady=5)
    
    def _create_emotion_tab(self, parent):
        """Create emotion settings tab"""
        # Enable emotion
        self.vars['emotion.enabled'] = tk.BooleanVar(value=True)
        ttk.Checkbutton(parent, text="Enable Emotion Analysis", variable=self.vars['emotion.enabled']).grid(row=0, column=0, columnspan=2, sticky=tk.W, pady=5)
        
        # Emotion threshold
        ttk.Label(parent, text="Emotion Confidence Threshold:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.vars['emotion.threshold'] = tk.DoubleVar(value=0.3)
        scale = ttk.Scale(parent, from_=0.1, to=1.0, variable=self.vars['emotion.threshold'], orient=tk.HORIZONTAL, length=200)
        scale.grid(row=1, column=1, sticky=tk.W, pady=5)
        threshold_label = ttk.Label(parent, text="0.30")
        threshold_label.grid(row=1, column=2, sticky=tk.W, pady=5)
        
        def update_threshold_label(*args):
            threshold_label.config(text=f"{self.vars['emotion.threshold'].get():.2f}")
        self.vars['emotion.threshold'].trace('w', update_threshold_label)
    
    def _create_recording_tab(self, parent):
        """Create recording settings tab"""
        # FPS
        ttk.Label(parent, text="Recording FPS:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.vars['recording.fps'] = tk.IntVar(value=30)
        ttk.Spinbox(parent, from_=15, to=60, increment=5, textvariable=self.vars['recording.fps'], width=10).grid(row=0, column=1, sticky=tk.W, pady=5)
        
        # Quality
        ttk.Label(parent, text="Quality:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.vars['recording.quality'] = tk.StringVar(value="high")
        quality_combo = ttk.Combobox(parent, textvariable=self.vars['recording.quality'], values=["low", "medium", "high"], state="readonly", width=15)
        quality_combo.grid(row=1, column=1, sticky=tk.W, pady=5)
        
        # Record only faces
        self.vars['recording.record_only_faces'] = tk.BooleanVar(value=False)
        ttk.Checkbutton(parent, text="Record Only When Faces Detected", variable=self.vars['recording.record_only_faces']).grid(row=2, column=0, columnspan=2, sticky=tk.W, pady=5)
    
    def _load_settings(self):
        """Load current settings into dialog"""
        for key in self.vars:
            value = self.config_manager.get(key)
            if value is not None:
                if isinstance(self.vars[key], tk.BooleanVar):
                    self.vars[key].set(bool(value))
                elif isinstance(self.vars[key], tk.IntVar):
                    self.vars[key].set(int(value))
                elif isinstance(self.vars[key], tk.DoubleVar):
                    self.vars[key].set(float(value))
                elif isinstance(self.vars[key], tk.StringVar):
                    self.vars[key].set(str(value))
    
    def _on_save(self):
        """Handle save button click"""
        try:
            # Save all settings
            for key, var in self.vars.items():
                value = var.get()
                self.config_manager.set(key, value)
            
            self.config_manager.save_config()
            
            if self.on_save:
                self.on_save()
            
            messagebox.showinfo("Success", "Settings saved successfully!")
            self.dialog.destroy()
        except Exception as e:
            logger.error(f"Error saving settings: {e}")
            messagebox.showerror("Error", f"Failed to save settings: {e}")
    
    def _on_reset(self):
        """Reset to default settings"""
        if messagebox.askyesno("Confirm", "Reset all settings to defaults?"):
            self.config_manager.config = self.config_manager._get_default_config()
            self._load_settings()

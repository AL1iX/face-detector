"""
Control Panel - Main controls for the application
"""
import tkinter as tk
from tkinter import ttk
import logging
from .styles import ModernStyles

logger = logging.getLogger(__name__)


class ControlPanel(ttk.LabelFrame):
    """Control panel with main application controls"""
    
    def __init__(self, parent, on_start=None, on_stop=None, on_settings=None, 
                 on_record_start=None, on_record_stop=None):
        super().__init__(parent, text="⚙️ Controls", padding=15)
        
        self.on_start = on_start
        self.on_stop = on_stop
        self.on_settings = on_settings
        self.on_record_start = on_record_start
        self.on_record_stop = on_record_stop
        
        self.is_running = False
        self.is_recording = False
        
        # Main controls frame
        controls_frame = ttk.Frame(self)
        controls_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Detection controls group
        detection_frame = ttk.LabelFrame(controls_frame, text="Detection", padding=10)
        detection_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        self.start_button = ttk.Button(
            detection_frame, 
            text="▶ Start Detection", 
            command=self._on_start_clicked,
            style='Success.TButton',
            width=22
        )
        self.start_button.pack(side=tk.LEFT, padx=5)
        
        self.stop_button = ttk.Button(
            detection_frame, 
            text="⏹ Stop Detection", 
            command=self._on_stop_clicked,
            style='Danger.TButton',
            state=tk.DISABLED,
            width=22
        )
        self.stop_button.pack(side=tk.LEFT, padx=5)
        
        # Recording controls group
        recording_frame = ttk.LabelFrame(controls_frame, text="Recording", padding=10)
        recording_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        self.record_button = ttk.Button(
            recording_frame,
            text="🔴 Start Recording",
            command=self._on_record_clicked,
            style='Warning.TButton',
            width=22
        )
        self.record_button.pack(side=tk.LEFT, padx=5)
        
        # Settings button
        settings_frame = ttk.Frame(controls_frame)
        settings_frame.pack(side=tk.LEFT, fill=tk.Y)
        
        self.settings_button = ttk.Button(
            settings_frame,
            text="⚙️ Settings",
            command=self._on_settings_clicked,
            style='Primary.TButton',
            width=18
        )
        self.settings_button.pack(padx=5, pady=5)
        
        # Status indicator frame
        status_frame = ttk.Frame(self)
        status_frame.pack(fill=tk.X)
        
        # Create modern status indicator
        self.status_indicator_frame, self.status_canvas, self.status_label = \
            ModernStyles.create_status_indicator(status_frame, "Status: Stopped", 
                                                ModernStyles.COLORS['danger'])
        self.status_indicator_frame.pack(anchor=tk.W)
    
    def _on_start_clicked(self):
        """Handle start button click"""
        if self.on_start:
            self.on_start()
        self.set_running(True)
    
    def _on_stop_clicked(self):
        """Handle stop button click"""
        if self.on_stop:
            self.on_stop()
        self.set_running(False)
    
    def _on_settings_clicked(self):
        """Handle settings button click"""
        if self.on_settings:
            self.on_settings()
    
    def _on_record_clicked(self):
        """Handle record button click"""
        if self.is_recording:
            if self.on_record_stop:
                self.on_record_stop()
            self.set_recording(False)
        else:
            if self.on_record_start:
                self.on_record_start()
            self.set_recording(True)
    
    def set_recording(self, recording: bool):
        """Update recording state"""
        self.is_recording = recording
        if recording:
            self.record_button.config(text="⏹ Stop Recording", state=tk.NORMAL)
        else:
            self.record_button.config(text="🔴 Start Recording", state=tk.NORMAL)
    
    def set_running(self, running: bool):
        """Update running state"""
        self.is_running = running
        colors = ModernStyles.COLORS
        if running:
            self.start_button.config(state=tk.DISABLED)
            self.stop_button.config(state=tk.NORMAL)
            ModernStyles.update_status_indicator(
                self.status_canvas, 
                self.status_label, 
                "Status: Running", 
                colors['success']
            )
        else:
            self.start_button.config(state=tk.NORMAL)
            self.stop_button.config(state=tk.DISABLED)
            ModernStyles.update_status_indicator(
                self.status_canvas, 
                self.status_label, 
                "Status: Stopped", 
                colors['danger']
            )

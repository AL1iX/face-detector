"""
Video Panel - Displays video feed with face detection results
"""
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk, ImageDraw, ImageFont
import cv2
import numpy as np
from typing import Optional
import logging
import time
from .styles import ModernStyles

logger = logging.getLogger(__name__)


class VideoPanel(ttk.Frame):
    """Panel for displaying video feed"""
    
    def __init__(self, parent, width=1280, height=720):
        super().__init__(parent)
        self.width = width
        self.height = height
        self.current_frame: Optional[np.ndarray] = None
        
        # FPS tracking
        self.frame_times = []
        self.display_fps = 0.0
        self.last_fps_update = time.perf_counter()
        
        # Create container with border
        container = ttk.Frame(self, relief=tk.SUNKEN, borderwidth=2)
        container.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        
        # Create label for video display
        self.video_label = ttk.Label(
            container, 
            text="📹 Initializing camera...",
            font=('Segoe UI', 11),
            foreground=ModernStyles.COLORS['text_secondary'],
            anchor=tk.CENTER
        )
        self.video_label.pack(fill=tk.BOTH, expand=True)
        
        # FPS overlay label (positioned absolutely)
        self.fps_overlay = tk.Label(
            container,
            text="",
            font=('Segoe UI', 10, 'bold'),
            bg='black',
            fg='white',
            padx=8,
            pady=4
        )
        self.fps_overlay.place(relx=0.98, rely=0.02, anchor=tk.NE)
        self.fps_overlay.lower()  # Behind video
        
        # PhotoImage reference (must be kept)
        self.photo: Optional[ImageTk.PhotoImage] = None
        
    def update_frame(self, frame: np.ndarray, fps: Optional[float] = None):
        """
        Update the displayed frame
        
        Args:
            frame: BGR frame from OpenCV
            fps: Optional FPS value to display
        """
        if frame is None or frame.size == 0:
            return
        
        # Track FPS
        current_time = time.perf_counter()
        self.frame_times.append(current_time)
        # Keep only last 30 frame times
        if len(self.frame_times) > 30:
            self.frame_times.pop(0)
        
        # Calculate display FPS
        if len(self.frame_times) > 1:
            time_span = self.frame_times[-1] - self.frame_times[0]
            if time_span > 0:
                self.display_fps = (len(self.frame_times) - 1) / time_span
        
        # Use provided FPS or calculated
        display_fps = fps if fps is not None else self.display_fps
        
        self.current_frame = frame.copy()
        
        # Resize frame to fit panel if needed
        h, w = frame.shape[:2]
        if w > self.width or h > self.height:
            scale = min(self.width / w, self.height / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert to PIL Image
        pil_image = Image.fromarray(frame_rgb)
        
        # Draw FPS on image
        if display_fps > 0:
            draw = ImageDraw.Draw(pil_image)
            try:
                # Try to use a nice font
                font = ImageFont.truetype("arial.ttf", 16)
            except:
                font = ImageFont.load_default()
            
            fps_text = f"FPS: {display_fps:.1f}"
            # Draw background rectangle
            bbox = draw.textbbox((0, 0), fps_text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            padding = 4
            draw.rectangle(
                [(w - text_width - padding * 2, padding),
                 (w - padding, text_height + padding * 2)],
                fill='black'
            )
            # Draw text
            draw.text(
                (w - text_width - padding, padding + 2),
                fps_text,
                fill='white',
                font=font
            )
        
        # Convert to PhotoImage
        self.photo = ImageTk.PhotoImage(image=pil_image)
        
        # Update label
        self.video_label.configure(image=self.photo, text="")
        
        # Update FPS overlay
        if display_fps > 0:
            color = 'green' if display_fps >= 25 else 'orange' if display_fps >= 15 else 'red'
            self.fps_overlay.config(
                text=f"FPS: {display_fps:.1f}",
                fg=color
            )
            self.fps_overlay.lift()
    
    def get_current_frame(self) -> Optional[np.ndarray]:
        """Get the current displayed frame"""
        return self.current_frame
    
    def clear(self):
        """Clear the video display"""
        self.video_label.configure(
            image="", 
            text="📹 No video feed",
            font=('Segoe UI', 11),
            foreground=ModernStyles.COLORS['text_secondary']
        )
        self.fps_overlay.config(text="")
        self.current_frame = None
        self.photo = None
        self.frame_times.clear()
        self.display_fps = 0.0

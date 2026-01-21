"""
Video Recorder - Records video with face detection annotations
"""
import cv2
import os
from datetime import datetime
from typing import Optional
import logging
import json

logger = logging.getLogger(__name__)


class VideoRecorder:
    """Records video with annotations"""
    
    def __init__(self, output_dir: str = "data/recordings"):
        """
        Initialize video recorder
        
        Args:
            output_dir: Directory to save recordings
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.is_recording = False
        self.writer: Optional[cv2.VideoWriter] = None
        self.output_path: Optional[str] = None
        self.metadata_path: Optional[str] = None
        self.metadata = []
        self.frame_count = 0
        self.fps = 30.0
        self.width = 1280
        self.height = 720
    
    def start_recording(self, width: int = 1280, height: int = 720, fps: float = 30.0,
                       record_only_faces: bool = False):
        """
        Start recording video
        
        Args:
            width: Video width
            height: Video height
            fps: Frames per second
            record_only_faces: Only record when faces are detected
        """
        if self.is_recording:
            logger.warning("Already recording")
            return
        
        self.width = width
        self.height = height
        self.fps = fps
        self.record_only_faces = record_only_faces
        
        # Generate filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_path = os.path.join(self.output_dir, f"recording_{timestamp}.mp4")
        self.metadata_path = os.path.join(self.output_dir, f"recording_{timestamp}_metadata.json")
        
        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(
            self.output_path,
            fourcc,
            fps,
            (width, height)
        )
        
        if not self.writer.isOpened():
            logger.error("Failed to initialize video writer")
            self.writer = None
            return
        
        self.is_recording = True
        self.frame_count = 0
        self.metadata = []
        self.recording_start = datetime.now()
        
        logger.info(f"Recording started: {self.output_path}")
    
    def write_frame(self, frame, face_results=None):
        """
        Write a frame to the video
        
        Args:
            frame: Frame to write (BGR)
            face_results: List of FaceResult objects (optional)
        """
        if not self.is_recording or self.writer is None:
            return
        
        # Check if we should record this frame (if record_only_faces is enabled)
        if self.record_only_faces:
            if not face_results or len(face_results) == 0:
                return
        
        # Resize frame if needed
        h, w = frame.shape[:2]
        if w != self.width or h != self.height:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        
        # Write frame
        self.writer.write(frame)
        self.frame_count += 1
        
        # Record metadata if faces detected
        if face_results:
            timestamp = datetime.now().isoformat()
            frame_metadata = {
                'frame': self.frame_count,
                'timestamp': timestamp,
                'faces': []
            }
            
            for face_result in face_results:
                face_meta = {
                    'name': face_result.name,
                    'confidence': face_result.confidence,
                    'bbox': face_result.bbox,
                    'age': face_result.age,
                    'gender': face_result.gender,
                    'emotion': face_result.emotion
                }
                frame_metadata['faces'].append(face_meta)
            
            self.metadata.append(frame_metadata)
    
    def stop_recording(self):
        """Stop recording and save metadata"""
        if not self.is_recording:
            return
        
        self.is_recording = False
        
        if self.writer:
            self.writer.release()
            self.writer = None
        
        # Save metadata
        if self.metadata_path and self.metadata:
            recording_info = {
                'start_time': self.recording_start.isoformat(),
                'end_time': datetime.now().isoformat(),
                'duration': (datetime.now() - self.recording_start).total_seconds(),
                'fps': self.fps,
                'resolution': {'width': self.width, 'height': self.height},
                'total_frames': self.frame_count,
                'frames_with_faces': len(self.metadata),
                'frames': self.metadata
            }
            
            with open(self.metadata_path, 'w', encoding='utf-8') as f:
                json.dump(recording_info, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Metadata saved: {self.metadata_path}")
        
        logger.info(f"Recording stopped: {self.output_path} ({self.frame_count} frames)")
        
        output_path = self.output_path
        self.output_path = None
        self.metadata_path = None
        self.metadata = []
        
        return output_path
    
    def is_active(self) -> bool:
        """Check if recording is active"""
        return self.is_recording

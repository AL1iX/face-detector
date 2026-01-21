"""
Utility functions for Face Detector application
"""
import cv2
import numpy as np
import os
from typing import Optional, Tuple, List
import logging

logger = logging.getLogger(__name__)


def resize_frame(frame: np.ndarray, 
                 max_width: int = 1280, 
                 max_height: int = 720) -> np.ndarray:
    """
    Resize frame while maintaining aspect ratio
    
    Args:
        frame: Input frame
        max_width: Maximum width
        max_height: Maximum height
        
    Returns:
        Resized frame
    """
    height, width = frame.shape[:2]
    
    # Calculate scaling factor
    scale = min(max_width / width, max_height / height, 1.0)
    
    if scale < 1.0:
        new_width = int(width * scale)
        new_height = int(height * scale)
        frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
    
    return frame


def draw_text_with_background(frame: np.ndarray,
                              text: str,
                              position: Tuple[int, int],
                              font: int = cv2.FONT_HERSHEY_SIMPLEX,
                              font_scale: float = 0.6,
                              text_color: Tuple[int, int, int] = (255, 255, 255),
                              bg_color: Tuple[int, int, int] = (0, 0, 0),
                              thickness: int = 2,
                              padding: int = 5) -> np.ndarray:
    """
    Draw text with background rectangle
    
    Args:
        frame: Frame to draw on
        text: Text to draw
        position: (x, y) position
        font: Font type
        font_scale: Font scale
        text_color: Text color (BGR)
        bg_color: Background color (BGR)
        thickness: Text thickness
        padding: Padding around text
        
    Returns:
        Frame with text drawn
    """
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )
    
    x, y = position
    
    # Draw background rectangle
    cv2.rectangle(
        frame,
        (x - padding, y - text_height - padding),
        (x + text_width + padding, y + baseline + padding),
        bg_color,
        -1
    )
    
    # Draw text
    cv2.putText(
        frame,
        text,
        (x, y),
        font,
        font_scale,
        text_color,
        thickness
    )
    
    return frame


def ensure_directory(directory: str) -> bool:
    """
    Ensure directory exists, create if not
    
    Args:
        directory: Directory path
        
    Returns:
        True if directory exists or was created
    """
    try:
        if not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
            logger.info(f"Created directory: {directory}")
        return True
    except Exception as e:
        logger.error(f"Failed to create directory {directory}: {e}")
        return False


def validate_image_file(filepath: str) -> bool:
    """
    Validate if file is a valid image
    
    Args:
        filepath: Path to image file
        
    Returns:
        True if valid image
    """
    try:
        img = cv2.imread(filepath)
        return img is not None
    except Exception:
        return False


def get_supported_image_extensions() -> Tuple[str, ...]:
    """Get tuple of supported image file extensions"""
    return ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


def calculate_face_confidence(face_distance: float, 
                              threshold: float = 0.6) -> float:
    """
    Calculate face recognition confidence score
    
    Args:
        face_distance: Euclidean distance between face encodings
        threshold: Maximum distance for a match
        
    Returns:
        Confidence score (0.0 - 1.0)
    """
    if face_distance <= threshold:
        # Confidence decreases linearly from 1.0 at distance 0 to 0.5 at threshold
        confidence = 1.0 - (face_distance / threshold) * 0.5
        return max(0.5, confidence)
    else:
        # Confidence decreases exponentially after threshold
        excess = face_distance - threshold
        confidence = 0.5 * np.exp(-excess / threshold)
        return max(0.0, confidence)

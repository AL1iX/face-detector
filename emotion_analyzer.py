"""
Emotion Analyzer - Analyzes facial expressions to detect emotions
Uses FER (Facial Expression Recognition) library
"""
import cv2
import numpy as np
from typing import Optional, Dict, Tuple
import logging

logger = logging.getLogger(__name__)

# Try to import FER
try:
    from fer import FER
    FER_AVAILABLE = True
except ImportError:
    FER_AVAILABLE = False
    logger.warning("FER library not available. Emotion analysis will be disabled.")


class EmotionAnalyzer:
    """Analyzes emotions from facial images"""
    
    def __init__(self):
        """Initialize emotion analyzer"""
        self.fer_detector = None
        self.enabled = False
        
        if FER_AVAILABLE:
            try:
                self.fer_detector = FER(mtcnn=True)  # Use MTCNN for better accuracy
                self.enabled = True
                logger.info("Emotion analyzer initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize emotion analyzer: {e}")
                self.enabled = False
        else:
            logger.warning("FER not available, emotion analysis disabled")
    
    def analyze_emotion(self, face_image: np.ndarray) -> Optional[Dict[str, float]]:
        """
        Analyze emotion from a face image
        
        Args:
            face_image: BGR image containing a face (cropped face region)
            
        Returns:
            Dictionary with emotion scores or None if analysis failed
        """
        if not self.enabled or self.fer_detector is None:
            return None
        
        try:
            # FER expects RGB image
            face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            
            # Analyze emotions
            emotions = self.fer_detector.detect_emotions(face_rgb)
            
            if emotions and len(emotions) > 0:
                # Return the first face's emotions
                return emotions[0]['emotions']
            
            return None
        except Exception as e:
            logger.debug(f"Error analyzing emotion: {e}")
            return None
    
    def get_dominant_emotion(self, emotion_scores: Optional[Dict[str, float]], 
                            threshold: float = 0.3) -> Optional[Tuple[str, float]]:
        """
        Get the dominant emotion from emotion scores
        
        Args:
            emotion_scores: Dictionary with emotion scores
            threshold: Minimum confidence threshold
            
        Returns:
            Tuple of (emotion_name, confidence) or None
        """
        if not emotion_scores:
            return None
        
        # Find emotion with highest score
        dominant_emotion = max(emotion_scores.items(), key=lambda x: x[1])
        
        if dominant_emotion[1] >= threshold:
            return dominant_emotion
        
        return None
    
    def is_enabled(self) -> bool:
        """Check if emotion analyzer is enabled"""
        return self.enabled

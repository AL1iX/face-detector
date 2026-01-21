"""
Face Detector - Production-ready face detection and recognition
Uses InsightFace for detection + embeddings, MediaPipe for dense landmarks
"""
import cv2
import numpy as np
from typing import Optional, List, Tuple
from dataclasses import dataclass
import logging
import importlib

# Try to import MediaPipe solutions correctly
try:
    import mediapipe as mp
    if hasattr(mp, 'solutions'):
        mp_face_mesh = mp.solutions.face_mesh
    else:
        # Fallback for some versions/platforms
        import mediapipe.python.solutions.face_mesh as mp_face_mesh
except ImportError:
    mp_face_mesh = None

logger = logging.getLogger(__name__)

@dataclass
class FaceResult:
    """Data class for face detection results"""
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    landmarks: np.ndarray  # Dense landmarks (MediaPipe) if enabled
    encoding: Optional[np.ndarray] = None  # InsightFace embedding (512-dim)
    name: str = "Unknown"
    confidence: float = 0.0
    age: Optional[int] = None  # Age in years
    gender: Optional[str] = None  # "Male" or "Female"
    emotion: Optional[str] = None  # Dominant emotion
    emotion_confidence: Optional[float] = None  # Emotion confidence score


class FaceDetector:
    """
    Face detector using InsightFace for detection+recognition embeddings,
    and MediaPipe FaceMesh for dense landmarks (optional).
    """
    
    def __init__(self, 
                 insight_app,  # Shared InsightFace instance
                 min_detection_confidence: float = 0.5,
                 enable_landmarks: bool = True,
                 emotion_analyzer=None):
        """
        Initialize face detector
        
        Args:
            insight_app: Shared InsightFace FaceAnalysis instance
            min_detection_confidence: Minimum confidence threshold for face detection
            enable_landmarks: Enable MediaPipe FaceMesh (dense landmarks)
            emotion_analyzer: Optional EmotionAnalyzer instance
        """
        self.insight_app = insight_app
        self.min_detection_confidence = min_detection_confidence
        self.enable_landmarks = enable_landmarks
        self.emotion_analyzer = emotion_analyzer
        
        # Recognition cache (for stable faces)
        self.recognition_cache = {}  # embedding_hash -> name
        self.cache_max_size = 50
        
        # Initialize MediaPipe Face Mesh for landmarks (468 points)
        if enable_landmarks and mp_face_mesh is not None:
            try:
                self.face_mesh = mp_face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=5,
                    refine_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5
                )
            except Exception as e:
                logger.warning(f"Failed to initialize MediaPipe FaceMesh: {e}")
                self.face_mesh = None
                self.enable_landmarks = False
        else:
            if enable_landmarks and mp_face_mesh is None:
                logger.warning("MediaPipe FaceMesh not available, landmarks disabled")
            self.face_mesh = None
        
        logger.info(f"FaceDetector initialized (landmarks={enable_landmarks})")
    
    def process_frame(self, 
                     frame: np.ndarray, 
                     face_database=None, 
                     show_landmarks: bool = True,
                     return_face_results: bool = False) -> tuple:
        """
        Process a single frame: detect faces, recognize, and draw landmarks
        
        Args:
            frame: BGR image frame from OpenCV
            face_database: FaceDatabase instance for recognition (optional)
            show_landmarks: Whether to show facial landmarks
            
        Returns:
            Processed frame with annotations
        """
        if frame is None or frame.size == 0:
            if return_face_results:
                return frame, []
            return frame
        
        try:
            height, width = frame.shape[:2]
        except (AttributeError, IndexError):
            logger.warning("Invalid frame shape")
            if return_face_results:
                return frame, []
            return frame

        # Detect faces + embeddings using InsightFace
        try:
            insight_faces = self.insight_app.get(frame)
        except Exception as e:
            logger.error(f"Error in InsightFace detection: {e}")
            if return_face_results:
                return frame, []
            return frame
        
        face_results: List[FaceResult] = []

        for face in insight_faces:
            try:
                det_score = float(getattr(face, "det_score", 0.0))
                if det_score < self.min_detection_confidence:
                    continue

                bbox = np.asarray(face.bbox, dtype=np.int32)
                x1, y1, x2, y2 = [int(v) for v in bbox]
                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2 = max(0, min(x2, width - 1))
                y2 = max(0, min(y2, height - 1))

                # Get normalized embedding
                embedding = getattr(face, "normed_embedding", None)
                if embedding is None:
                    embedding = np.asarray(face.embedding, dtype=np.float32)
                    embedding = embedding / (np.linalg.norm(embedding) + 1e-12)
                else:
                    embedding = np.asarray(embedding, dtype=np.float32)

                # Get age and gender from InsightFace
                age = None
                gender = None
                if hasattr(face, 'age') and face.age is not None:
                    age = int(face.age)
                if hasattr(face, 'gender') and face.gender is not None:
                    gender = "Female" if face.gender == 0 else "Male"

                # Recognition with caching
                name = "Detected"
                if face_database is not None and len(face_database.known_face_encodings) > 0:
                    # Create hash for caching (use first few values)
                    embedding_hash = hash(tuple(embedding[:10].tolist()))
                    if embedding_hash in self.recognition_cache:
                        name = self.recognition_cache[embedding_hash]
                    else:
                        name = face_database.recognize_face(embedding)
                        # Cache result
                        if len(self.recognition_cache) >= self.cache_max_size:
                            # Remove oldest entry (simple FIFO)
                            self.recognition_cache.pop(next(iter(self.recognition_cache)))
                        self.recognition_cache[embedding_hash] = name

                # Emotion analysis (if enabled)
                emotion = None
                emotion_confidence = None
                if self.emotion_analyzer and self.emotion_analyzer.is_enabled():
                    try:
                        # Extract face region for emotion analysis
                        face_region = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
                        if face_region.size > 0:
                            emotion_scores = self.emotion_analyzer.analyze_emotion(face_region)
                            if emotion_scores:
                                dominant = self.emotion_analyzer.get_dominant_emotion(emotion_scores, threshold=0.3)
                                if dominant:
                                    emotion, emotion_confidence = dominant
                    except Exception as e:
                        logger.debug(f"Error in emotion analysis: {e}")

                face_results.append(
                    FaceResult(
                        bbox=(x1, y1, x2, y2),
                        landmarks=np.array([], dtype=np.int32),
                        encoding=embedding,
                        name=name,
                        confidence=det_score,
                        age=age,
                        gender=gender,
                        emotion=emotion,
                        emotion_confidence=emotion_confidence,
                    )
                )
            except Exception as e:
                logger.error(f"Error processing face: {e}")
                continue

        # Dense landmarks (MediaPipe FaceMesh) - only if enabled and requested
        if show_landmarks and self.enable_landmarks and self.face_mesh is not None:
            try:
                self._draw_mediapipe_facemesh(frame)
            except Exception as e:
                logger.debug(f"Error drawing landmarks: {e}")

        # Draw boxes + labels
        try:
            self._draw_results(frame, face_results)
        except Exception as e:
            logger.error(f"Error drawing results: {e}")
        
        if return_face_results:
            return frame, face_results
        return frame
    
    def _draw_results(self, frame: np.ndarray, face_results: List[FaceResult]) -> None:
        """Draw bounding boxes and labels on frame"""
        for face_result in face_results:
            x1, y1, x2, y2 = face_result.bbox
            
            # Determine color based on recognition
            if face_result.name != "Unknown" and face_result.name != "Detected":
                color = (0, 255, 0)  # Green for recognized
            else:
                color = (0, 0, 255)  # Red for unknown/detected
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label background and text
            label_parts = [face_result.name]
            
            # Add age and gender if available
            if face_result.age is not None and face_result.gender:
                label_parts.append(f"{face_result.gender[0]}, {face_result.age}")
            elif face_result.age is not None:
                label_parts.append(f"{face_result.age} y.o.")
            elif face_result.gender:
                label_parts.append(face_result.gender[0])
            
            # Add emotion if available
            if face_result.emotion:
                emotion_emoji = self._get_emotion_emoji(face_result.emotion)
                label_parts.append(f"{emotion_emoji} {face_result.emotion}")
            
            if face_result.confidence > 0:
                label_parts.append(f"({face_result.confidence:.2f})")
            
            label = " | ".join(label_parts)
            
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            # Label background
            cv2.rectangle(
                frame,
                (x1, y1 - text_height - 10),
                (x1 + text_width, y1),
                color,
                -1
            )
            
            # Label text
            cv2.putText(
                frame,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

    def _draw_mediapipe_facemesh(self, frame_bgr: np.ndarray) -> None:
        """Draw MediaPipe FaceMesh landmarks for all detected faces"""
        if self.face_mesh is None:
            return

        try:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            h, w = frame_bgr.shape[:2]
            res = self.face_mesh.process(rgb)
            if not res.multi_face_landmarks:
                return

            # Draw points only (fast) - optimized
            for face_landmarks in res.multi_face_landmarks:
                # Only draw every 3rd point for better performance
                for i, lm in enumerate(face_landmarks.landmark):
                    if i % 3 == 0:  # Skip some points for performance
                        x = int(lm.x * w)
                        y = int(lm.y * h)
                        if 0 <= x < w and 0 <= y < h:
                            cv2.circle(frame_bgr, (x, y), 1, (0, 255, 255), -1)
        except Exception as e:
            logger.debug(f"Error in MediaPipe FaceMesh: {e}")
    
    def _get_emotion_emoji(self, emotion: str) -> str:
        """Get emoji for emotion"""
        emotion_emojis = {
            'angry': '😠',
            'disgust': '🤢',
            'fear': '😨',
            'happy': '😊',
            'sad': '😢',
            'surprise': '😲',
            'neutral': '😐'
        }
        return emotion_emojis.get(emotion.lower(), '😐')
    
    def __del__(self):
        """Cleanup resources"""
        if hasattr(self, 'face_mesh') and self.face_mesh:
            self.face_mesh.close()

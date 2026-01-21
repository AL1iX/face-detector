"""
Face Database - Production-ready face database management
Uses NumPy vectorization for fast face matching with cosine similarity
"""
import os
import cv2
import numpy as np
from typing import Optional, List
import logging

logger = logging.getLogger(__name__)


class FaceDatabase:
    """
    Optimized face database with vectorized operations
    Uses NumPy for fast cosine similarity calculations
    """
    
    def __init__(self, insight_app, tolerance: float = 0.4):
        """
        Initialize face database
        
        Args:
            insight_app: Shared InsightFace FaceAnalysis instance
            tolerance: Cosine distance threshold for a match.
                      Lower is more strict. Typical range: 0.25-0.45.
        """
        self.insight_app = insight_app
        self.known_face_encodings: List[np.ndarray] = []
        self.known_face_names: List[str] = []
        self.tolerance = tolerance
        self._encodings_matrix: Optional[np.ndarray] = None
    
    def load_known_faces(self, directory: str) -> int:
        """
        Load known faces from a directory
        
        Each image file should be named after the person (e.g., "john.jpg", "mary.png")
        Multiple images of the same person are supported (use same name with different extensions)
        
        Args:
            directory: Path to directory containing face images
            
        Returns:
            Number of faces loaded
        """
        if not os.path.exists(directory):
            logger.warning(f"Directory '{directory}' does not exist. Creating it...")
            os.makedirs(directory, exist_ok=True)
            return 0
        
        supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
        loaded_count = 0
        failed_count = 0
        
        # Get all image files
        image_files = [
            f for f in os.listdir(directory)
            if f.lower().endswith(supported_formats)
        ]
        
        if not image_files:
            logger.info(f"No image files found in '{directory}'. Add face images to enable recognition.")
            return 0
        
        logger.info(f"Loading faces from {len(image_files)} image(s)...")
        
        for filename in sorted(image_files):
            image_path = os.path.join(directory, filename)
            
            try:
                image_bgr = cv2.imread(image_path)
                if image_bgr is None:
                    failed_count += 1
                    logger.warning(f"  ✗ Failed to read image {filename}")
                    continue

                faces = self.insight_app.get(image_bgr)
                if len(faces) > 0:
                    # Use the best detection
                    best_face = max(faces, key=lambda f: float(getattr(f, "det_score", 0.0)))
                    embedding = getattr(best_face, "normed_embedding", None)
                    if embedding is None:
                        embedding = np.asarray(best_face.embedding, dtype=np.float32)
                        embedding = embedding / (np.linalg.norm(embedding) + 1e-12)
                    else:
                        embedding = np.asarray(embedding, dtype=np.float32)

                    self.known_face_encodings.append(embedding)
                    
                    # Extract name from filename (without extension)
                    name = os.path.splitext(filename)[0]
                    self.known_face_names.append(name)
                    loaded_count += 1
                    logger.info(f"  ✓ Loaded: {name} from {filename}")
                else:
                    failed_count += 1
                    logger.warning(f"  ✗ No face found in {filename}")
            
            except Exception as e:
                failed_count += 1
                logger.error(f"  ✗ Error loading {filename}: {str(e)}")
        
        # Update encodings matrix for fast lookup
        if loaded_count > 0:
            self._update_encodings_matrix()
            logger.info(f"Successfully loaded {loaded_count} face(s). {failed_count} file(s) failed.")
        else:
            logger.warning(f"No faces loaded from '{directory}'. Add face images to enable recognition.")
        
        return loaded_count
    
    def _update_encodings_matrix(self):
        """Update the NumPy matrix of encodings for fast vectorized operations"""
        if len(self.known_face_encodings) > 0:
            self._encodings_matrix = np.array(self.known_face_encodings, dtype=np.float32)
        else:
            self._encodings_matrix = None
    
    def recognize_face(self, face_encoding: np.ndarray) -> str:
        """
        Recognize a face by comparing embedding with known faces (optimized)
        
        Uses vectorized cosine similarity for fast matching
        
        Args:
            face_encoding: Face embedding vector (InsightFace, 512-dim)
            
        Returns:
            Name of the person or "Unknown" if no match found
        """
        if len(self.known_face_encodings) == 0:
            return "Unknown"

        face_encoding = np.asarray(face_encoding, dtype=np.float32)
        # Ensure normalized
        norm = np.linalg.norm(face_encoding)
        if norm > 0:
            face_encoding = face_encoding / norm
        
        if self._encodings_matrix is None:
            self._update_encodings_matrix()
        enc = self._encodings_matrix
        if enc is None:
            return "Unknown"

        # Cosine similarity = dot product of normalized vectors
        similarities = np.dot(enc, face_encoding)
        # Cosine distance = 1 - similarity
        distances = 1.0 - similarities
        
        # Find best match
        best_match_index = np.argmin(distances)
        best_distance = distances[best_match_index]
        
        if best_distance <= self.tolerance:
            return self.known_face_names[best_match_index]
        else:
            return "Unknown"
    
    def add_face(self, face_encoding: np.ndarray, name: str) -> bool:
        """
        Add a new face to the database
        
        Args:
            face_encoding: Face embedding vector (InsightFace, 512-dim)
            name: Name of the person
            
        Returns:
            True if added successfully
        """
        if face_encoding is None or len(face_encoding) < 128:
            logger.error(f"Invalid face encoding for {name}")
            return False

        face_encoding = np.asarray(face_encoding, dtype=np.float32)
        norm = np.linalg.norm(face_encoding)
        if norm > 0:
            face_encoding = face_encoding / norm
        
        self.known_face_encodings.append(face_encoding)
        self.known_face_names.append(name)
        self._update_encodings_matrix()
        logger.info(f"Added face: {name}")
        return True
    
    def get_face_count(self) -> int:
        """Get number of known faces"""
        return len(self.known_face_names)
    
    def clear(self):
        """Clear all known faces"""
        self.known_face_encodings.clear()
        self.known_face_names.clear()
        self._encodings_matrix = None
        logger.info("Face database cleared")

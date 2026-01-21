"""
Statistics - Tracks face detection and recognition statistics
"""
import json
import os
from datetime import datetime
from typing import Dict, List, Optional
from collections import defaultdict
import logging
import pandas as pd

logger = logging.getLogger(__name__)


class StatisticsLogger:
    """Logs and tracks face detection statistics"""
    
    def __init__(self, stats_dir: str = "data/statistics"):
        """
        Initialize statistics logger
        
        Args:
            stats_dir: Directory to save statistics files
        """
        self.stats_dir = stats_dir
        os.makedirs(stats_dir, exist_ok=True)
        
        # In-memory statistics
        self.face_appearances: Dict[str, List[Dict]] = defaultdict(list)  # name -> [appearances]
        self.current_faces: Dict[str, datetime] = {}  # name -> first_seen_time
        self.session_start = datetime.now()
        
        # Load existing statistics
        self._load_statistics()
    
    def log_face_appearance(self, name: str, confidence: float, age: Optional[int] = None, 
                           gender: Optional[str] = None, emotion: Optional[str] = None):
        """
        Log face appearance
        
        Args:
            name: Name of the person (or "Unknown")
            confidence: Detection confidence
            age: Age if available
            gender: Gender if available
            emotion: Emotion if available
        """
        timestamp = datetime.now()
        
        # If face is new in this frame, record start time
        if name not in self.current_faces:
            self.current_faces[name] = timestamp
        
        # Log appearance
        appearance = {
            'timestamp': timestamp.isoformat(),
            'confidence': confidence,
            'age': age,
            'gender': gender,
            'emotion': emotion
        }
        self.face_appearances[name].append(appearance)
    
    def log_face_disappearance(self, name: str):
        """
        Log face disappearance
        
        Args:
            name: Name of the person
        """
        if name in self.current_faces:
            start_time = self.current_faces[name]
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            # Update last appearance with duration
            if self.face_appearances[name]:
                self.face_appearances[name][-1]['duration'] = duration
            
            del self.current_faces[name]
    
    def update_current_faces(self, detected_names: List[str]):
        """
        Update current faces list and log disappearances
        
        Args:
            detected_names: List of currently detected face names
        """
        detected_set = set(detected_names)
        current_set = set(self.current_faces.keys())
        
        # Log disappearances
        for name in current_set - detected_set:
            self.log_face_disappearance(name)
    
    def get_statistics(self) -> Dict:
        """
        Get current statistics
        
        Returns:
            Dictionary with statistics
        """
        stats = {
            'session_start': self.session_start.isoformat(),
            'session_duration': (datetime.now() - self.session_start).total_seconds(),
            'total_detections': sum(len(apps) for apps in self.face_appearances.values()),
            'unique_faces': len(self.face_appearances),
            'current_faces': len(self.current_faces),
            'faces': {}
        }
        
        for name, appearances in self.face_appearances.items():
            total_duration = sum(
                app.get('duration', 0) for app in appearances
            )
            
            stats['faces'][name] = {
                'appearances': len(appearances),
                'total_duration': total_duration,
                'average_confidence': sum(app['confidence'] for app in appearances) / len(appearances) if appearances else 0,
                'last_seen': appearances[-1]['timestamp'] if appearances else None,
                'emotions': self._count_emotions(appearances),
                'age_gender': self._get_age_gender_stats(appearances)
            }
        
        return stats
    
    def _count_emotions(self, appearances: List[Dict]) -> Dict[str, int]:
        """Count emotions from appearances"""
        emotions = defaultdict(int)
        for app in appearances:
            if app.get('emotion'):
                emotions[app['emotion']] += 1
        return dict(emotions)
    
    def _get_age_gender_stats(self, appearances: List[Dict]) -> Dict:
        """Get age and gender statistics"""
        ages = [app['age'] for app in appearances if app.get('age')]
        genders = [app['gender'] for app in appearances if app.get('gender')]
        
        stats = {}
        if ages:
            stats['average_age'] = sum(ages) / len(ages)
            stats['min_age'] = min(ages)
            stats['max_age'] = max(ages)
        
        if genders:
            gender_counts = defaultdict(int)
            for g in genders:
                gender_counts[g] += 1
            stats['gender_distribution'] = dict(gender_counts)
        
        return stats
    
    def export_to_csv(self, filename: Optional[str] = None) -> str:
        """
        Export statistics to CSV
        
        Args:
            filename: Optional filename (default: auto-generated)
            
        Returns:
            Path to saved file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"statistics_{timestamp}.csv"
        
        filepath = os.path.join(self.stats_dir, filename)
        
        # Prepare data for CSV
        rows = []
        for name, appearances in self.face_appearances.items():
            for app in appearances:
                rows.append({
                    'name': name,
                    'timestamp': app['timestamp'],
                    'confidence': app['confidence'],
                    'age': app.get('age'),
                    'gender': app.get('gender'),
                    'emotion': app.get('emotion'),
                    'duration': app.get('duration', 0)
                })
        
        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(filepath, index=False)
            logger.info(f"Statistics exported to {filepath}")
        else:
            logger.warning("No statistics to export")
        
        return filepath
    
    def export_to_json(self, filename: Optional[str] = None) -> str:
        """
        Export statistics to JSON
        
        Args:
            filename: Optional filename (default: auto-generated)
            
        Returns:
            Path to saved file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"statistics_{timestamp}.json"
        
        filepath = os.path.join(self.stats_dir, filename)
        
        stats = self.get_statistics()
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Statistics exported to {filepath}")
        return filepath
    
    def _load_statistics(self):
        """Load existing statistics from files"""
        # This could load previous session statistics if needed
        pass
    
    def reset(self):
        """Reset current session statistics"""
        self.face_appearances.clear()
        self.current_faces.clear()
        self.session_start = datetime.now()
        logger.info("Statistics reset")

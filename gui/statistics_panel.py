"""
Statistics Panel - Displays face detection statistics
"""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from datetime import datetime
import logging
from statistics import StatisticsLogger
from .styles import ModernStyles

logger = logging.getLogger(__name__)


class StatisticsPanel(ttk.LabelFrame):
    """Panel for displaying statistics"""
    
    def __init__(self, parent, statistics_logger: StatisticsLogger):
        super().__init__(parent, text="📊 Statistics", padding=12)
        
        self.statistics_logger = statistics_logger
        self.is_visible = True  # Track visibility
        
        # Create UI
        self._create_ui()
        
        # Start auto-refresh with longer interval (2-3 seconds)
        self.after(2500, self._refresh_loop)
    
    def _create_ui(self):
        """Create the user interface"""
        # Summary frame with modern styling
        summary_frame = ttk.LabelFrame(self, text="Summary", padding=10)
        summary_frame.pack(fill=tk.X, pady=(0, 12))
        
        # Summary labels with better styling
        self.total_label = ttk.Label(
            summary_frame, 
            text="Total Detections: 0", 
            font=('Segoe UI', 10, 'bold'),
            foreground=ModernStyles.COLORS['text_primary']
        )
        self.total_label.pack(anchor=tk.W, pady=2)
        
        self.unique_label = ttk.Label(
            summary_frame, 
            text="Unique Faces: 0",
            font=('Segoe UI', 9)
        )
        self.unique_label.pack(anchor=tk.W, pady=2)
        
        self.current_label = ttk.Label(
            summary_frame, 
            text="Currently Detected: 0",
            font=('Segoe UI', 9)
        )
        self.current_label.pack(anchor=tk.W, pady=2)
        
        # Scrollable text for detailed stats with modern styling
        text_frame = ttk.Frame(self)
        text_frame.pack(fill=tk.BOTH, expand=True)
        
        self.stats_text = tk.Text(
            text_frame, 
            height=10, 
            wrap=tk.WORD, 
            state=tk.DISABLED,
            font=('Consolas', 9),
            bg=ModernStyles.COLORS['surface'],
            fg=ModernStyles.COLORS['text_primary'],
            relief=tk.SUNKEN,
            borderwidth=1,
            padx=8,
            pady=8
        )
        scrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.stats_text.yview)
        self.stats_text.configure(yscrollcommand=scrollbar.set)
        
        self.stats_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Buttons frame
        buttons_frame = ttk.Frame(self)
        buttons_frame.pack(fill=tk.X, pady=(10, 0))
        
        self.export_csv_button = ttk.Button(
            buttons_frame,
            text="Export CSV",
            command=self._export_csv,
            width=15
        )
        self.export_csv_button.pack(side=tk.LEFT, padx=5)
        
        self.export_json_button = ttk.Button(
            buttons_frame,
            text="Export JSON",
            command=self._export_json,
            width=15
        )
        self.export_json_button.pack(side=tk.LEFT, padx=5)
        
        self.reset_button = ttk.Button(
            buttons_frame,
            text="Reset",
            command=self._reset_stats,
            width=15
        )
        self.reset_button.pack(side=tk.LEFT, padx=5)
    
    def _refresh_loop(self):
        """Auto-refresh statistics display"""
        try:
            # Only refresh if panel is visible
            if self.is_visible:
                self.refresh_display()
            # Schedule next refresh in 2.5 seconds (optimized)
            self.after(2500, self._refresh_loop)
        except Exception as e:
            logger.error(f"Error in refresh loop: {e}")
            # Try again after 2.5 seconds
            self.after(2500, self._refresh_loop)
    
    def refresh_display(self):
        """Refresh the statistics display"""
        stats = self.statistics_logger.get_statistics()
        
        # Update summary
        self.total_label.config(text=f"Total Detections: {stats['total_detections']}")
        self.unique_label.config(text=f"Unique Faces: {stats['unique_faces']}")
        self.current_label.config(text=f"Currently Detected: {stats['current_faces']}")
        
        # Update detailed stats
        self.stats_text.config(state=tk.NORMAL)
        self.stats_text.delete(1.0, tk.END)
        
        # Format statistics
        lines = []
        lines.append(f"Session Duration: {stats['session_duration']:.1f} seconds\n")
        lines.append("-" * 50 + "\n")
        
        for name, face_stats in sorted(stats['faces'].items()):
            lines.append(f"\n{name}:")
            lines.append(f"  Appearances: {face_stats['appearances']}")
            lines.append(f"  Total Duration: {face_stats['total_duration']:.1f}s")
            lines.append(f"  Avg Confidence: {face_stats['average_confidence']:.2f}")
            
            if face_stats.get('emotions'):
                emotions_str = ", ".join(f"{k}: {v}" for k, v in face_stats['emotions'].items())
                lines.append(f"  Emotions: {emotions_str}")
            
            if face_stats.get('age_gender'):
                ag = face_stats['age_gender']
                if 'average_age' in ag:
                    lines.append(f"  Avg Age: {ag['average_age']:.1f}")
                if 'gender_distribution' in ag:
                    gender_str = ", ".join(f"{k}: {v}" for k, v in ag['gender_distribution'].items())
                    lines.append(f"  Gender: {gender_str}")
            
            if face_stats.get('last_seen'):
                lines.append(f"  Last Seen: {face_stats['last_seen']}")
        
        self.stats_text.insert(1.0, "\n".join(lines))
        self.stats_text.config(state=tk.DISABLED)
    
    def _export_csv(self):
        """Export statistics to CSV"""
        try:
            filepath = self.statistics_logger.export_to_csv()
            messagebox.showinfo("Success", f"Statistics exported to:\n{filepath}")
        except Exception as e:
            logger.error(f"Error exporting CSV: {e}")
            messagebox.showerror("Error", f"Failed to export CSV: {e}")
    
    def _export_json(self):
        """Export statistics to JSON"""
        try:
            filepath = self.statistics_logger.export_to_json()
            messagebox.showinfo("Success", f"Statistics exported to:\n{filepath}")
        except Exception as e:
            logger.error(f"Error exporting JSON: {e}")
            messagebox.showerror("Error", f"Failed to export JSON: {e}")
    
    def _reset_stats(self):
        """Reset statistics"""
        if messagebox.askyesno("Confirm", "Reset all statistics?"):
            self.statistics_logger.reset()
            self.refresh_display()

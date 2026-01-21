"""
Face Database Panel - Management interface for known faces
"""
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
import os
from PIL import Image, ImageTk
import cv2
import numpy as np
from typing import Optional, Callable
import logging
from .styles import ModernStyles

logger = logging.getLogger(__name__)


class FaceDatabasePanel(ttk.LabelFrame):
    """Panel for managing face database"""
    
    def __init__(self, parent, face_database, on_capture_request=None):
        super().__init__(parent, text="👥 Face Database", padding=12)
        
        self.face_database = face_database
        self.on_capture_request = on_capture_request
        
        # Create UI
        self._create_ui()
        
        # Load and display faces
        self.refresh_faces()
    
    def _create_ui(self):
        """Create the user interface"""
        # Buttons frame with better spacing
        buttons_frame = ttk.Frame(self)
        buttons_frame.pack(fill=tk.X, pady=(0, 12))
        
        # Capture button
        self.capture_button = ttk.Button(
            buttons_frame,
            text="📷 Capture Face",
            command=self._on_capture_clicked,
            width=18
        )
        self.capture_button.pack(side=tk.LEFT, padx=(0, 5))
        
        # Add from file button
        self.add_file_button = ttk.Button(
            buttons_frame,
            text="📁 Add from File",
            command=self._on_add_file_clicked,
            width=18
        )
        self.add_file_button.pack(side=tk.LEFT, padx=5)
        
        # Refresh button
        self.refresh_button = ttk.Button(
            buttons_frame,
            text="🔄 Refresh",
            command=self.refresh_faces,
            width=15
        )
        self.refresh_button.pack(side=tk.LEFT, padx=5)
        
        # Scrollable frame for faces with modern styling
        canvas = tk.Canvas(
            self, 
            height=200,
            bg=ModernStyles.COLORS['surface'],
            highlightthickness=1,
            highlightbackground=ModernStyles.COLORS['border']
        )
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        self.scrollable_frame = ttk.Frame(canvas)
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        self.canvas = canvas
        self.faces_frame = self.scrollable_frame
    
    def _on_capture_clicked(self):
        """Handle capture button click"""
        if self.on_capture_request:
            self.on_capture_request()
        else:
            messagebox.showinfo("Info", "Please start detection first to capture faces.")
    
    def _on_add_file_clicked(self):
        """Handle add from file button click"""
        from tkinter import filedialog
        
        file_path = filedialog.askopenfilename(
            title="Select face image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            try:
                # Get name from user
                name = simpledialog.askstring(
                    "Face Name",
                    "Enter name for this face:",
                    initialvalue=os.path.splitext(os.path.basename(file_path))[0]
                )
                
                if name:
                    self._add_face_from_file(file_path, name)
            except Exception as e:
                logger.error(f"Error adding face from file: {e}")
                messagebox.showerror("Error", f"Failed to add face: {e}")
    
    def _add_face_from_file(self, file_path: str, name: str):
        """Add face from image file"""
        try:
            image = cv2.imread(file_path)
            if image is None:
                raise ValueError("Could not read image file")
            
            # Use face_database to process and add face
            faces = self.face_database.insight_app.get(image)
            if len(faces) > 0:
                best_face = max(faces, key=lambda f: float(getattr(f, "det_score", 0.0)))
                embedding = getattr(best_face, "normed_embedding", None)
                if embedding is None:
                    embedding = np.asarray(best_face.embedding, dtype=np.float32)
                    embedding = embedding / (np.linalg.norm(embedding) + 1e-12)
                else:
                    embedding = np.asarray(embedding, dtype=np.float32)
                
                # Save image to known_faces directory
                known_faces_dir = "data/known_faces"
                os.makedirs(known_faces_dir, exist_ok=True)
                
                # Save with name
                ext = os.path.splitext(file_path)[1]
                save_path = os.path.join(known_faces_dir, f"{name}{ext}")
                cv2.imwrite(save_path, image)
                
                # Add to database
                self.face_database.add_face(embedding, name)
                
                messagebox.showinfo("Success", f"Face '{name}' added successfully!")
                self.refresh_faces()
            else:
                messagebox.showwarning("Warning", "No face detected in the image.")
        except Exception as e:
            logger.error(f"Error adding face: {e}")
            messagebox.showerror("Error", f"Failed to add face: {e}")
    
    def capture_and_add_face(self, frame: np.ndarray, bbox: tuple):
        """Capture face from current frame and add to database"""
        x1, y1, x2, y2 = bbox
        face_region = frame[y1:y2, x1:x2]
        
        if face_region.size == 0:
            messagebox.showwarning("Warning", "Invalid face region.")
            return
        
        try:
            # Get name from user
            name = simpledialog.askstring("Face Name", "Enter name for this face:")
            
            if not name:
                return
            
            # Process face with InsightFace
            faces = self.face_database.insight_app.get(face_region)
            if len(faces) > 0:
                best_face = max(faces, key=lambda f: float(getattr(f, "det_score", 0.0)))
                embedding = getattr(best_face, "normed_embedding", None)
                if embedding is None:
                    embedding = np.asarray(best_face.embedding, dtype=np.float32)
                    embedding = embedding / (np.linalg.norm(embedding) + 1e-12)
                else:
                    embedding = np.asarray(embedding, dtype=np.float32)
                
                # Save image
                known_faces_dir = "data/known_faces"
                os.makedirs(known_faces_dir, exist_ok=True)
                save_path = os.path.join(known_faces_dir, f"{name}.jpg")
                cv2.imwrite(save_path, face_region)
                
                # Add to database
                self.face_database.add_face(embedding, name)
                
                messagebox.showinfo("Success", f"Face '{name}' captured and added!")
                self.refresh_faces()
            else:
                messagebox.showwarning("Warning", "Could not process face.")
        except Exception as e:
            logger.error(f"Error capturing face: {e}")
            messagebox.showerror("Error", f"Failed to capture face: {e}")
    
    def refresh_faces(self):
        """Refresh the face list display"""
        # Clear existing faces
        for widget in self.faces_frame.winfo_children():
            widget.destroy()
        
        # Load faces from directory
        known_faces_dir = "data/known_faces"
        if not os.path.exists(known_faces_dir):
            ttk.Label(self.faces_frame, text="No faces in database").pack(pady=10)
            return
        
        # Get all image files
        image_files = [
            f for f in os.listdir(known_faces_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))
        ]
        
        if not image_files:
            ttk.Label(self.faces_frame, text="No faces in database").pack(pady=10)
            return
        
        # Display faces in grid with modern card style
        for idx, filename in enumerate(sorted(image_files)):
            # Create card frame with border
            card_frame = tk.Frame(
                self.faces_frame,
                bg=ModernStyles.COLORS['surface'],
                relief=tk.RAISED,
                borderwidth=1,
                padx=8,
                pady=8
            )
            card_frame.grid(row=idx // 3, column=idx % 3, padx=6, pady=6, sticky=tk.NSEW)
            
            # Load and display thumbnail
            try:
                image_path = os.path.join(known_faces_dir, filename)
                img = cv2.imread(image_path)
                if img is not None:
                    # Resize to thumbnail with better quality
                    img_resized = cv2.resize(img, (90, 90), interpolation=cv2.INTER_AREA)
                    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                    pil_image = Image.fromarray(img_rgb)
                    photo = ImageTk.PhotoImage(image=pil_image)
                    
                    # Name (without extension)
                    name = os.path.splitext(filename)[0]
                    
                    # Thumbnail label with border
                    thumb_label = tk.Label(
                        card_frame, 
                        image=photo,
                        bg=ModernStyles.COLORS['surface'],
                        relief=tk.SUNKEN,
                        borderwidth=1
                    )
                    thumb_label.image = photo  # Keep reference
                    thumb_label.pack(pady=(0, 5))
                    
                    # Name label with better styling
                    name_label = tk.Label(
                        card_frame, 
                        text=name, 
                        font=('Segoe UI', 9, 'bold'),
                        bg=ModernStyles.COLORS['surface'],
                        fg=ModernStyles.COLORS['text_primary']
                    )
                    name_label.pack(pady=(0, 5))
                    
                    # Delete button with modern style
                    delete_btn = ttk.Button(
                        card_frame,
                        text="🗑️ Delete",
                        command=lambda n=name, p=image_path: self._delete_face(n, p),
                        width=12
                    )
                    delete_btn.pack()
            except Exception as e:
                logger.error(f"Error loading face thumbnail {filename}: {e}")
    
    def _delete_face(self, name: str, image_path: str):
        """Delete a face from database"""
        if messagebox.askyesno("Confirm", f"Delete face '{name}'?"):
            try:
                # Remove from database
                if name in self.face_database.known_face_names:
                    idx = self.face_database.known_face_names.index(name)
                    self.face_database.known_face_names.pop(idx)
                    self.face_database.known_face_encodings.pop(idx)
                    self.face_database._update_encodings_matrix()
                
                # Delete image file
                if os.path.exists(image_path):
                    os.remove(image_path)
                
                messagebox.showinfo("Success", f"Face '{name}' deleted.")
                self.refresh_faces()
            except Exception as e:
                logger.error(f"Error deleting face: {e}")
                messagebox.showerror("Error", f"Failed to delete face: {e}")

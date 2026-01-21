"""
Modern GUI Styles - Custom styling for the application
"""
import tkinter as tk
from tkinter import ttk


class ModernStyles:
    """Modern styling configuration"""
    
    # Color scheme
    COLORS = {
        'primary': '#2196F3',      # Blue
        'primary_dark': '#1976D2',
        'success': '#4CAF50',      # Green
        'danger': '#F44336',       # Red
        'warning': '#FF9800',      # Orange
        'background': '#F5F5F5',   # Light gray
        'surface': '#FFFFFF',      # White
        'text_primary': '#212121',  # Dark gray
        'text_secondary': '#757575', # Medium gray
        'border': '#E0E0E0',       # Light border
        'accent': '#FF5722',       # Deep orange
    }
    
    @staticmethod
    def apply_theme(root: tk.Tk):
        """Apply modern theme to the root window"""
        style = ttk.Style()
        
        # Try to use a modern theme
        available_themes = style.theme_names()
        if 'clam' in available_themes:
            style.theme_use('clam')
        elif 'alt' in available_themes:
            style.theme_use('alt')
        
        colors = ModernStyles.COLORS
        
        # Configure ttk styles
        style.configure('TFrame', background=colors['background'])
        style.configure('TLabelFrame', background=colors['background'], 
                       borderwidth=1, relief=tk.SOLID)
        style.configure('TLabelFrame.Label', background=colors['background'],
                       foreground=colors['text_primary'], font=('Segoe UI', 9, 'bold'))
        
        # Button styles
        style.configure('TButton', padding=8, font=('Segoe UI', 9))
        style.map('TButton',
                 background=[('active', colors['primary']),
                           ('!active', colors['primary'])],
                 foreground=[('active', 'white'),
                           ('!active', 'white')])
        
        # Success button (for Start)
        style.configure('Success.TButton',
                       background=colors['success'],
                       foreground='white',
                       padding=8)
        style.map('Success.TButton',
                 background=[('active', '#45a049'),
                           ('!active', colors['success']),
                           ('disabled', '#cccccc')],
                 foreground=[('active', 'white'),
                           ('!active', 'white'),
                           ('disabled', '#666666')])
        
        # Danger button (for Stop)
        style.configure('Danger.TButton',
                       background=colors['danger'],
                       foreground='white',
                       padding=8)
        style.map('Danger.TButton',
                 background=[('active', '#da190b'),
                           ('!active', colors['danger']),
                           ('disabled', '#cccccc')],
                 foreground=[('active', 'white'),
                           ('!active', 'white'),
                           ('disabled', '#666666')])
        
        # Warning button (for Recording)
        style.configure('Warning.TButton',
                       background=colors['warning'],
                       foreground='white',
                       padding=8)
        style.map('Warning.TButton',
                 background=[('active', '#e68900'),
                           ('!active', colors['warning']),
                           ('disabled', '#cccccc')],
                 foreground=[('active', 'white'),
                           ('!active', 'white'),
                           ('disabled', '#666666')])
        
        # Primary button (for Settings)
        style.configure('Primary.TButton',
                       background=colors['primary'],
                       foreground='white',
                       padding=8)
        style.map('Primary.TButton',
                 background=[('active', colors['primary_dark']),
                           ('!active', colors['primary'])],
                 foreground=[('active', 'white'),
                           ('!active', 'white')])
        
        # Label styles
        style.configure('TLabel', background=colors['background'],
                       foreground=colors['text_primary'], font=('Segoe UI', 9))
        style.configure('Heading.TLabel', background=colors['background'],
                       foreground=colors['text_primary'], font=('Segoe UI', 10, 'bold'))
        style.configure('Status.TLabel', font=('Segoe UI', 9, 'bold'))
        
        # Status indicator styles
        style.configure('StatusIndicator.TLabel', font=('Segoe UI', 9, 'bold'))
        
        # Entry styles
        style.configure('TEntry', padding=5, borderwidth=1,
                       fieldbackground=colors['surface'])
        
        # Text widget background
        root.configure(bg=colors['background'])
        
        return style
    
    @staticmethod
    def create_status_indicator(parent, text: str, color: str = None):
        """Create a modern status indicator"""
        frame = ttk.Frame(parent)
        
        # Status circle
        canvas = tk.Canvas(frame, width=12, height=12, highlightthickness=0,
                         bg=ModernStyles.COLORS['background'])
        canvas.pack(side=tk.LEFT, padx=(0, 8))
        
        # Draw circle
        color = color or ModernStyles.COLORS['danger']
        canvas.create_oval(2, 2, 10, 10, fill=color, outline=color)
        
        # Status text
        label = ttk.Label(frame, text=text, style='StatusIndicator.TLabel',
                         foreground=ModernStyles.COLORS['text_primary'])
        label.pack(side=tk.LEFT)
        
        return frame, canvas, label
    
    @staticmethod
    def update_status_indicator(canvas, label, text: str, color: str):
        """Update status indicator"""
        canvas.delete('all')
        canvas.create_oval(2, 2, 10, 10, fill=color, outline=color)
        label.config(text=text)

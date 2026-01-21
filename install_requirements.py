"""
Installation script for Face Detector dependencies
All packages install via pip without compilation (Windows-friendly)
"""
import subprocess
import sys
import os

def run_command(cmd, description):
    """Run a command and return success status"""
    print(f"\n{'='*50}")
    print(f"{description}...")
    print('='*50)
    try:
        result = subprocess.run(cmd, shell=True, check=True, 
                              capture_output=True, text=True)
        if result.stdout:
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error: {e.stderr if e.stderr else 'Unknown error'}")
        return False

def main():
    print("="*50)
    print("Face Detector - Installation Script")
    print("="*50)
    
    # Check Python version
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("ERROR: Python 3.8 or higher is required!")
        print(f"Current version: {sys.version}")
        sys.exit(1)
    
    print(f"\nPython version: {sys.version}")
    print(f"Python executable: {sys.executable}")
    
    # Step 1: Upgrade pip
    print("\n[1/2] Upgrading pip...")
    run_command(f"{sys.executable} -m pip install --upgrade pip", "Upgrading pip")
    
    # Step 2: Install project dependencies
    print("\n[2/2] Installing dependencies from requirements.txt...")
    
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    requirements_file = os.path.join(script_dir, "requirements.txt")
    
    if not os.path.exists(requirements_file):
        print(f"ERROR: requirements.txt not found at {requirements_file}")
        print(f"Current working directory: {os.getcwd()}")
        sys.exit(1)
    
    # Use absolute path and quote it for Windows compatibility
    requirements_path = os.path.abspath(requirements_file)
    print(f"Installing from: {requirements_path}")
    
    if not run_command(f'"{sys.executable}" -m pip install -r "{requirements_path}"',
                       "Installing requirements"):
        print("\nERROR: Failed to install requirements.")
        print("\nTroubleshooting:")
        print("1. Make sure you have internet connection")
        print("2. Try upgrading pip: python -m pip install --upgrade pip")
        print("3. Try installing packages one by one:")
        print("   pip install opencv-python numpy Pillow pyyaml")
        print("   pip install mediapipe insightface onnxruntime")
        sys.exit(1)
    
    print("\n" + "="*50)
    print("Installation completed successfully!")
    print("="*50)
    print("\nYou can now run the application with:")
    print("  python main.py")
    print("\nNote: On first run, InsightFace will download models (~100-200 MB).")
    print("This happens automatically and only once.")
    print("\nOptional: If you have an NVIDIA GPU and want more speed:")
    print("  pip uninstall onnxruntime")
    print("  pip install onnxruntime-gpu")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInstallation cancelled by user.")
        sys.exit(1)

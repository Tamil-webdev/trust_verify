import os
import sys
import subprocess
import time
from pathlib import Path

def run_command(command, cwd=None):
    print(f"Running: {' '.join(command)}")
    return subprocess.run(command, cwd=cwd)

def main():
    root_dir = Path(__file__).resolve().parent
    backend_dir = root_dir / 'backend'
    frontend_dir = root_dir / 'frontend'
    
    # 1. Install dependencies if needed
    print("Checking dependencies...")
    run_command([sys.executable, "-m", "pip", "install", "-r", str(root_dir / "requirements.txt")])
    
    # 2. Check if frontend is built
    dist_dir = frontend_dir / 'dist'
    if not dist_dir.exists():
        print("Frontend dist not found. Building frontend...")
        if (frontend_dir / 'node_modules').exists():
            run_command(["npm", "run", "build"], cwd=str(frontend_dir))
        else:
            print("Installing frontend dependencies...")
            run_command(["npm", "install"], cwd=str(frontend_dir))
            run_command(["npm", "run", "build"], cwd=str(frontend_dir))
            
    # 3. Start backend
    print("Starting TrustVerify backend...")
    # Add root to python path so 'backend' can be imported
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root_dir) + os.pathsep + env.get("PYTHONPATH", "")
    
    try:
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"],
            cwd=str(root_dir),
            env=env
        )
        print("\nTrustVerify is running!")
        print("Open your browser at: http://localhost:8000")
        print("Press Ctrl+C to stop.")
        process.wait()
    except KeyboardInterrupt:
        print("\nStopping TrustVerify...")
        process.terminate()

if __name__ == "__main__":
    main()

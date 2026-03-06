#!/usr/bin/env python3
"""
Server manager for Qwen3 Web Chat
Handles starting and stopping the web service
"""
import os
import sys
import subprocess
import psutil
import time
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.logger import Logger
from utils.config import Config


def is_server_running() -> bool:
    """Check if server is already running"""
    if not Config.PID_FILE.exists():
        return False
    
    try:
        with open(Config.PID_FILE, 'r') as f:
            pid = int(f.read().strip())
        
        return psutil.pid_exists(pid)
    except (ValueError, FileNotFoundError):
        return False


def get_running_pid() -> int:
    """Get PID of running server"""
    try:
        with open(Config.PID_FILE, 'r') as f:
            return int(f.read().strip())
    except (ValueError, FileNotFoundError):
        return None


def stop_server() -> bool:
    """Stop running server"""
    if not is_server_running():
        Logger.warning("No server running")
        return True
    
    pid = get_running_pid()
    if not pid:
        Logger.error("Could not read PID from file")
        return False
    
    try:
        Logger.info(f"Stopping server (PID: {pid})...")
        
        process = psutil.Process(pid)
        process.terminate()
        
        # Wait for process to terminate
        try:
            process.wait(timeout=5)
        except psutil.TimeoutExpired:
            Logger.warning("Process did not terminate, killing...")
            process.kill()
            process.wait()
        
        # Remove PID file
        if Config.PID_FILE.exists():
            Config.PID_FILE.unlink()
        
        Logger.success("Server stopped")
        return True
    except psutil.NoSuchProcess:
        Logger.warning("Server process not found")
        if Config.PID_FILE.exists():
            Config.PID_FILE.unlink()
        return True
    except Exception as e:
        Logger.error(f"Failed to stop server: {e}")
        return False


def start_chainlit_server(port: int = 8000, model: str = "Qwen/Qwen3-8B", foreground: bool = False) -> bool:
    """Start Chainlit web UI server"""
    python_path = Config.get_venv_python()
    if not python_path:
        Logger.error(f"Virtual environment not found: {Config.VENV_DIR}")
        return False

    chainlit_app = Config.SCRIPTS_DIR / "serve" / "chainlit_app.py"
    if not chainlit_app.exists():
        Logger.error(f"chainlit_app.py not found: {chainlit_app}")
        return False

    cmd = [
        str(python_path), "-m", "chainlit", "run",
        str(chainlit_app),
        "--host", "0.0.0.0",
        "--port", str(port),
    ]

    env = os.environ.copy()
    env["HF_ENDPOINT"] = Config.HF_ENDPOINT
    env["QWEN3_MODEL"] = model

    if foreground:
        Logger.info(f"Starting Chainlit UI on http://localhost:{port} (foreground)...")
        Logger.info("Press Ctrl+C to stop\n")
        try:
            subprocess.run(cmd, env=env)
            return True
        except KeyboardInterrupt:
            Logger.info("Chainlit stopped")
            return True
        except Exception as e:
            Logger.error(f"Failed to start Chainlit: {e}")
            return False
    else:
        Logger.info("Starting Chainlit UI in background...")
        try:
            process = subprocess.Popen(
                cmd,
                stdout=open(Config.LOG_FILE, 'w'),
                stderr=subprocess.STDOUT,
                env=env,
                preexec_fn=os.setsid if hasattr(os, 'setsid') else None
            )
            with open(Config.PID_FILE, 'w') as f:
                f.write(str(process.pid))
            Logger.success("Chainlit UI started in background")
            Logger.info(f"📍 Access: http://localhost:{port}")
            Logger.info(f"📋 Log: tail -f {Config.LOG_FILE}")
            Logger.info(f"🛑 Stop: python cli.py serve stop")
            return True
        except Exception as e:
            Logger.error(f"Failed to start Chainlit: {e}")
            return False


def restart_server(port: int = 5000, model: str = "Qwen/Qwen3-8B") -> bool:
    """Restart Chainlit server"""
    Logger.info("Restarting server...")
    
    if not stop_server():
        Logger.error("Failed to stop server")
        return False
    
    time.sleep(1)
    
    return start_chainlit_server(port=port, model=model, foreground=False)


def status() -> bool:
    """Show server status"""
    if is_server_running():
        pid = get_running_pid()
        Logger.success(f"Server is running (PID: {pid})")
        Logger.info(f"📍 Access: http://localhost:5000")
        Logger.info(f"📋 Log: {Config.LOG_FILE}")
        if Config.LOG_FILE.exists():
            Logger.info("  Last 10 lines:")
            with open(Config.LOG_FILE, 'r') as f:
                lines = f.readlines()[-10:]
                for line in lines:
                    Logger.info(f"  {line.rstrip()}")
        return True
    else:
        Logger.warning("Server is not running")
        Logger.info("Start: python cli.py serve --start")
        return False


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Server Manager")
    parser.add_argument("--start", action="store_true", help="Start server")
    parser.add_argument("--stop", action="store_true", help="Stop server")
    parser.add_argument("--restart", action="store_true", help="Restart server")
    parser.add_argument("--status", action="store_true", help="Show status")
    parser.add_argument("--foreground", action="store_true", help="Run in foreground")
    parser.add_argument("--port", type=int, default=5000, help="Server port")
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Model name")
    
    args = parser.parse_args()
    
    if args.start:
        success = start_chainlit_server(port=args.port, model=args.model, foreground=args.foreground)
    elif args.stop:
        success = stop_server()
    elif args.restart:
        success = restart_server(port=args.port, model=args.model)
    elif args.status:
        success = status()
    else:
        success = status()
    
    sys.exit(0 if success else 1)

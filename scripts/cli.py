#!/usr/bin/env python3
"""
Unified CLI for Qwen3 Web Chat
Master control script for setup, verification, and service management
"""
import sys
import subprocess
from pathlib import Path

# Add scripts directory to path
SCRIPTS_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPTS_DIR))

from utils.logger import Logger
from utils.config import Config


def run_setup_command(cmd: list, description: str) -> bool:
    """Run a setup command"""
    try:
        Logger.info(f"{description}...")
        result = subprocess.run(cmd, cwd=str(SCRIPTS_DIR))
        return result.returncode == 0
    except Exception as e:
        Logger.error(f"Failed to run {description}: {e}")
        return False


def setup_venv():
    """Setup virtual environment"""
    cmd = [sys.executable, str(SCRIPTS_DIR / "setup" / "install_venv.py")]
    return run_setup_command(cmd, "Setting up virtual environment")


def check_env():
    """Check environment"""
    cmd = [sys.executable, str(SCRIPTS_DIR / "setup" / "check_env.py")]
    return run_setup_command(cmd, "Checking environment")


def serve_start(port: int = 5000, model: str = "Qwen/Qwen3-8B", foreground: bool = False):
    """Start Chainlit server"""
    from serve.server_manager import start_chainlit_server
    return start_chainlit_server(port=port, model=model, foreground=foreground)


def serve_stop():
    """Stop server"""
    from serve.server_manager import stop_server
    return stop_server()


def serve_restart(port: int = 5000, model: str = "Qwen/Qwen3-8B"):
    """Restart server"""
    from serve.server_manager import restart_server
    return restart_server(port=port, model=model)


def serve_status():
    """Show server status"""
    from serve.server_manager import status
    return status()


def main():
    """Main CLI entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Qwen3 Web Chat Control Panel",
        prog="python cli.py"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Setup commands
    setup_parser = subparsers.add_parser("setup", help="Setup and installation")
    setup_subparsers = setup_parser.add_subparsers(dest="setup_cmd")
    setup_subparsers.add_parser("venv", help="Setup virtual environment")
    setup_subparsers.add_parser("check", help="Check environment")
    
    # Serve commands
    serve_parser = subparsers.add_parser("serve", help="Start/stop service")
    serve_subparsers = serve_parser.add_subparsers(dest="serve_cmd")
    
    start_parser = serve_subparsers.add_parser("start", help="Start server")
    start_parser.add_argument("--port", type=int, default=5000, help="Server port")
    start_parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Model name")
    start_parser.add_argument("--foreground", action="store_true", help="Run in foreground")
    
    stop_parser = serve_subparsers.add_parser("stop", help="Stop server")
    
    restart_parser = serve_subparsers.add_parser("restart", help="Restart server")
    restart_parser.add_argument("--port", type=int, default=5000, help="Server port")
    restart_parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Model name")
    
    status_parser = serve_subparsers.add_parser("status", help="Show status")
    
    args = parser.parse_args()
    
    # Handle commands
    if args.command == "setup":
        if args.setup_cmd == "venv":
            return 0 if setup_venv() else 1
        elif args.setup_cmd == "check":
            return 0 if check_env() else 1
        else:
            setup_parser.print_help()
            return 1
    
    elif args.command == "serve":
        if args.serve_cmd == "start":
            return 0 if serve_start(
                port=args.port,
                model=args.model,
                foreground=args.foreground,
            ) else 1
        elif args.serve_cmd == "stop":
            return 0 if serve_stop() else 1
        elif args.serve_cmd == "restart":
            return 0 if serve_restart(
                port=args.port,
                model=args.model
            ) else 1
        elif args.serve_cmd == "status":
            return 0 if serve_status() else 1
        else:
            serve_parser.print_help()
            return 1
    
    else:
        # Show help and quick start
        Logger.plain("")
        Logger.plain("=" * 60)
        Logger.plain("  Qwen3 Web Chat Control Panel")
        Logger.plain("=" * 60)
        Logger.plain("")
        Logger.plain("🚀 Quick Start:")
        Logger.plain("")
        Logger.plain("  1. Setup environment (first time only):")
        Logger.plain("     python cli.py setup venv")
        Logger.plain("")
        Logger.plain("  2. Check environment:")
        Logger.plain("     python cli.py setup check")
        Logger.plain("")
        Logger.plain("  3. Start server:")
        Logger.plain("     python cli.py serve start              # Chainlit UI (background, port 5000)")
        Logger.plain("     python cli.py serve start --foreground # Chainlit UI (foreground)")
        Logger.plain("")
        Logger.plain("  4. Manage server:")
        Logger.plain("     python cli.py serve status")
        Logger.plain("     python cli.py serve stop")
        Logger.plain("     python cli.py serve restart")
        Logger.plain("")
        Logger.plain("  5. Access Chainlit UI:")
        Logger.plain("     http://localhost:5000")
        Logger.plain("")
        Logger.plain("📝 Advanced Options:")
        Logger.plain("")
        Logger.plain("  python cli.py serve start --port 8080 --model Qwen/Qwen3-14B")
        Logger.plain("")
        Logger.plain("=" * 60)
        Logger.plain("")
        
        parser.print_help()
        return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Environment check script for Qwen3 Web Chat
Check if all requirements are met
"""
import sys
import subprocess
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.logger import Logger
from utils.config import Config


def check_venv_exists():
    """Check if virtual environment exists"""
    if Config.is_venv_exists():
        Logger.success(f"Virtual environment exists: {Config.VENV_DIR}")
        return True
    else:
        Logger.error(f"Virtual environment not found: {Config.VENV_DIR}")
        Logger.info("Run: python scripts/setup/install_venv.py")
        return False


def check_dependencies():
    """Check if main dependencies are installed"""
    python_path = Config.get_venv_python()
    if not python_path:
        return False
    
    packages = [
        ('torch', 'PyTorch'),
        ('transformers', 'Transformers'),
        ('chainlit', 'Chainlit'),
    ]
    
    all_ok = True
    for package, name in packages:
        try:
            result = subprocess.run([str(python_path), "-c", f"import {package}"],
                                  capture_output=True, check=True)
            Logger.success(f"{name} is installed")
        except subprocess.CalledProcessError:
            Logger.error(f"{name} is not installed")
            all_ok = False
    
    return all_ok


def check_database():
    """Check if database exists"""
    if Config.DB_PATH.exists():
        Logger.success(f"Database exists: {Config.DB_PATH}")
        return True
    else:
        Logger.warning(f"Database not found: {Config.DB_PATH}")
        Logger.info("It will be created when service starts")
        return True


def check_cuda():
    """Check CUDA availability"""
    python_path = Config.get_venv_python()
    if not python_path:
        return False
    
    try:
        code = """
import torch
if torch.cuda.is_available():
    print(f"✓ CUDA is available")
    print(f"  Device: {torch.cuda.get_device_name(0)}")
    print(f"  Total memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("⚠ CUDA is not available, CPU mode will be used")
"""
        result = subprocess.run([str(python_path), "-c", code],
                              capture_output=True, text=True)
        Logger.plain(result.stdout)
        return True
    except Exception as e:
        Logger.warning(f"Failed to check CUDA: {e}")
        return False


def main():
    """Check environment"""
    Logger.plain("")
    Logger.plain("=" * 50)
    Logger.plain("  Qwen3 Web Chat Environment Check")
    Logger.plain("=" * 50)
    Logger.plain("")
    
    checks = [
        ("Virtual environment", check_venv_exists),
        ("Dependencies", check_dependencies),
        ("Database", check_database),
        ("CUDA/GPU", check_cuda),
    ]
    
    all_ok = True
    for check_name, check_func in checks:
        Logger.info(f"Checking {check_name}...")
        if not check_func():
            all_ok = False
        Logger.plain("")
    
    Logger.plain("=" * 50)
    if all_ok:
        Logger.success("All checks passed!")
    else:
        Logger.warning("Some checks failed")
    Logger.plain("=" * 50)
    Logger.plain("")
    
    return all_ok


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

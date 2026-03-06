"""
Environment setup script for Qwen3 Web Chat
Install and configure Python virtual environment with all dependencies
"""
import sys
import subprocess
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.logger import Logger
from utils.config import Config


def check_python():
    """Check if Python 3.8+ is available"""
    if sys.version_info < (3, 8):
        Logger.error(f"Python 3.8+ required, but got {sys.version_info.major}.{sys.version_info.minor}")
        return False
    
    Logger.success(f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} detected")
    return True


def check_virtualenv():
    """Check if virtualenv is installed"""
    try:
        import virtualenv
        Logger.success(f"virtualenv {virtualenv.__version__} detected")
        return True
    except ImportError:
        Logger.warning("virtualenv not found, installing...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "--user", "virtualenv"], 
                         check=True, capture_output=True)
            Logger.success("virtualenv installed")
            return True
        except subprocess.CalledProcessError as e:
            Logger.error(f"Failed to install virtualenv: {e}")
            return False


def create_venv():
    """Create Python virtual environment"""
    if Config.VENV_DIR.exists():
        Logger.warning(f"Virtual environment already exists: {Config.VENV_DIR}")
        return True
    
    Logger.info(f"Creating virtual environment: {Config.VENV_DIR}")
    try:
        subprocess.run([sys.executable, "-m", "virtualenv", str(Config.VENV_DIR)], 
                     check=True, capture_output=True)
        Logger.success("Virtual environment created")
        return True
    except subprocess.CalledProcessError as e:
        Logger.error(f"Failed to create virtual environment: {e}")
        return False


def install_dependencies():
    """Install Python dependencies in virtual environment"""
    python_path = Config.get_venv_python()
    if not python_path:
        Logger.error("Virtual environment not found")
        return False
    
    requirements_file = Config.PROJECT_ROOT / "requirements.txt"
    if not requirements_file.exists():
        Logger.error(f"requirements.txt not found: {requirements_file}")
        return False
    
    Logger.info("Installing dependencies (this may take several minutes)...")
    
    # Upgrade pip first
    Logger.info("Upgrading pip...")
    try:
        subprocess.run([str(python_path), "-m", "pip", "install", "--upgrade", "pip"],
                     check=True, capture_output=True)
        Logger.success("pip upgraded")
    except subprocess.CalledProcessError as e:
        Logger.warning(f"Failed to upgrade pip: {e}")
    
    # Configure PyPI mirror
    Logger.info("Configuring PyPI mirror...")
    try:
        subprocess.run([str(python_path), "-m", "pip", "config", "set", 
                       "global.index-url", Config.PYPI_MIRROR],
                     check=True, capture_output=True)
        Logger.success("PyPI mirror configured")
    except subprocess.CalledProcessError:
        Logger.warning("Failed to configure PyPI mirror, continuing...")
    
    # Install requirements
    Logger.info("Installing requirements...")
    try:
        subprocess.run([str(python_path), "-m", "pip", "install", "-r", str(requirements_file)],
                     check=True)
        Logger.success("Dependencies installed")
        return True
    except subprocess.CalledProcessError as e:
        Logger.error(f"Failed to install dependencies: {e}")
        return False


def verify_installation():
    """Verify critical dependencies are installed"""
    python_path = Config.get_venv_python()
    if not python_path:
        return False
    
    packages = {
        'torch': 'PyTorch',
        'transformers': 'Transformers',
        'chainlit': 'Chainlit',
    }
    
    Logger.info("Verifying installation...")
    all_ok = True
    
    for package, name in packages.items():
        try:
            code = f"import {package}; print({package}.__version__)"
            result = subprocess.run([str(python_path), "-c", code],
                                  capture_output=True, text=True, check=True)
            version = result.stdout.strip()
            Logger.success(f"{name}: {version}")
        except subprocess.CalledProcessError:
            Logger.error(f"{name} not installed")
            all_ok = False
    
    # Check CUDA availability
    try:
        code = "import torch; print('CUDA available:', torch.cuda.is_available()); print('CUDA device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
        result = subprocess.run([str(python_path), "-c", code],
                              capture_output=True, text=True, check=True)
        Logger.info(result.stdout.strip())
    except subprocess.CalledProcessError:
        Logger.warning("Failed to check CUDA")
    
    return all_ok


def main():
    """Setup virtual environment"""
    Logger.plain("=" * 50)
    Logger.plain("  Qwen3 Web Chat Environment Setup")
    Logger.plain("=" * 50)
    Logger.plain("")
    
    steps = [
        ("Checking Python", check_python),
        ("Checking virtualenv", check_virtualenv),
        ("Creating virtual environment", create_venv),
        ("Installing dependencies", install_dependencies),
        ("Verifying installation", verify_installation),
    ]
    
    for step_name, step_func in steps:
        Logger.info(f"Step: {step_name}...")
        if not step_func():
            Logger.error(f"Setup failed at: {step_name}")
            return False
        Logger.plain("")
    
    Logger.plain("=" * 50)
    Logger.success("Setup completed!")
    Logger.plain("=" * 50)
    Logger.plain("")
    Logger.plain(f"📍 Virtual environment: {Config.VENV_DIR}")
    Logger.plain(f"💾 Database: {Config.DB_PATH}")
    Logger.plain("")
    Logger.plain("🚀 Next steps:")
    Logger.plain("   python cli.py serve --start")
    Logger.plain("")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

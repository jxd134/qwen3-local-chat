"""
Configuration management for Qwen3 Web Chat
"""
from pathlib import Path
from typing import Optional


class Config:
    """Configuration singleton"""
    
    # Paths
    PROJECT_ROOT = Path(__file__).parent.parent.parent
    SCRIPTS_DIR = PROJECT_ROOT / "scripts"
    CHAINLIT_DB_PATH = Path.home() / ".qwen3_chainlit.db"
    DB_PATH = CHAINLIT_DB_PATH  # Alias for backward compatibility
    VENV_DIR = Path.home() / ".venvs" / "qwen3"
    LOGS_DIR = PROJECT_ROOT / "logs"
    LOG_FILE = LOGS_DIR / "qwen3_web.log"
    PID_FILE = LOGS_DIR / "qwen3_web.pid"
    
    # Server settings
    DEFAULT_PORT = 5000

    # Model settings
    DEFAULT_MODEL = "Qwen/Qwen3-8B"
    MAX_NEW_TOKENS = 8192
    HF_ENDPOINT = "https://hf-mirror.com"

    # PyPI mirror
    PYPI_MIRROR = "https://pypi.tuna.tsinghua.edu.cn/simple"

    # Resource management & monitoring
    CPU_MAX_UTILIZATION = 0.8
    GPU_MAX_UTILIZATION = 0.95
    ENABLE_RESOURCE_MONITORING = True
    LOG_PERFORMANCE_STATS = True
    
    @classmethod
    def get_venv_python(cls) -> Optional[Path]:
        """Get Python executable path in virtual environment"""
        if cls.VENV_DIR.exists():
            python_path = cls.VENV_DIR / "bin" / "python"
            if python_path.exists():
                return python_path
        return None
    
    @classmethod
    def is_venv_exists(cls) -> bool:
        """Check if virtual environment exists"""
        return cls.get_venv_python() is not None

"""
Simple logging utility module with performance monitoring
"""
import sys
from datetime import datetime
import time
from typing import Optional, Dict
import psutil


def _is_tty() -> bool:
    """Return True only when stdout is an interactive terminal (not a file/pipe)."""
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


class Logger:
    """Simple logger for console output"""

    @staticmethod
    def info(message: str):
        """Log info message"""
        timestamp = datetime.now().strftime('%H:%M:%S')
        if _is_tty():
            print(f"\033[94m[{timestamp}] ℹ️  {message}\033[0m")
        else:
            print(f"[{timestamp}] ℹ️  {message}")

    @staticmethod
    def success(message: str):
        """Log success message"""
        timestamp = datetime.now().strftime('%H:%M:%S')
        if _is_tty():
            print(f"\033[92m[{timestamp}] ✅ {message}\033[0m")
        else:
            print(f"[{timestamp}] ✅ {message}")

    @staticmethod
    def warning(message: str):
        """Log warning message"""
        timestamp = datetime.now().strftime('%H:%M:%S')
        if _is_tty():
            print(f"\033[93m[{timestamp}] ⚠️  {message}\033[0m")
        else:
            print(f"[{timestamp}] ⚠️  {message}")

    @staticmethod
    def error(message: str):
        """Log error message"""
        timestamp = datetime.now().strftime('%H:%M:%S')
        if _is_tty():
            print(f"\033[91m[{timestamp}] ❌ {message}\033[0m")
        else:
            print(f"[{timestamp}] ❌ {message}")

    @staticmethod
    def plain(message: str):
        """Print plain message without formatting"""
        print(message)


class PerformanceMonitor:
    """Monitor and log token generation performance metrics"""
    
    def __init__(self, name: str = "Generation"):
        """Initialize performance monitor
        
        Args:
            name: Name of the operation being monitored
        """
        self.name = name
        self.start_time = None
        self.token_count = 0
        self.think_tokens = 0
        self.answer_tokens = 0
        self.token_times = []  # Track time for each token
        self.think_start = None
        self.think_end = None
        self.answer_start = None
        self.answer_end = None
        self.last_stat_time = None
    
    def start(self):
        """Start monitoring"""
        self.start_time = time.time()
        self.last_stat_time = self.start_time
        Logger.info(f"[{self.name}] Performance monitoring started")
    
    def mark_think_start(self):
        """Mark the start of thinking phase"""
        self.think_start = time.time()
    
    def mark_think_end(self):
        """Mark the end of thinking phase"""
        self.think_end = time.time()
    
    def mark_answer_start(self):
        """Mark the start of answer phase"""
        self.answer_start = time.time()
    
    def mark_answer_end(self):
        """Mark the end of answer phase"""
        self.answer_end = time.time()
    
    def record_token(self, is_think: bool = False):
        """Record a token generation
        
        Args:
            is_think: Whether this token is part of thinking phase
        """
        self.token_count += 1
        if is_think:
            self.think_tokens += 1
        else:
            self.answer_tokens += 1
        self.token_times.append(time.time())
    
    def get_tokens_per_second(self, start_idx: int = 0, end_idx: Optional[int] = None) -> float:
        """Calculate tokens per second for a range of tokens
        
        Args:
            start_idx: Start index in token_times list
            end_idx: End index in token_times list (None = latest)
            
        Returns:
            Tokens per second
        """
        if end_idx is None:
            end_idx = len(self.token_times)
        
        if end_idx - start_idx < 1 or len(self.token_times) < 2:
            return 0.0
        
        if start_idx >= len(self.token_times):
            return 0.0
        
        time_span = self.token_times[min(end_idx - 1, len(self.token_times) - 1)] - self.token_times[start_idx]
        if time_span <= 0:
            return 0.0
        
        tokens = end_idx - start_idx
        return tokens / time_span
    
    def get_think_stats(self) -> Dict:
        """Get thinking phase statistics"""
        if not self.think_start or not self.think_end:
            return {}
        
        elapsed = self.think_end - self.think_start
        tokens_per_sec = self.think_tokens / elapsed if elapsed > 0 else 0
        
        return {
            "duration": elapsed,
            "token_count": self.think_tokens,
            "tokens_per_second": tokens_per_sec,
        }
    
    def get_answer_stats(self) -> Dict:
        """Get answer phase statistics"""
        if not self.answer_start or not self.answer_end:
            return {}
        
        elapsed = self.answer_end - self.answer_start
        tokens_per_sec = self.answer_tokens / elapsed if elapsed > 0 else 0
        
        return {
            "duration": elapsed,
            "token_count": self.answer_tokens,
            "tokens_per_second": tokens_per_sec,
        }
    
    def get_total_stats(self) -> Dict:
        """Get total generation statistics"""
        if not self.start_time:
            return {}
        
        elapsed = time.time() - self.start_time
        tokens_per_sec = self.token_count / elapsed if elapsed > 0 else 0
        
        return {
            "duration": elapsed,
            "token_count": self.token_count,
            "tokens_per_second": tokens_per_sec,
            "think_tokens": self.think_tokens,
            "answer_tokens": self.answer_tokens,
        }
    
    def get_system_stats(self) -> Dict:
        """Get current system resource usage"""
        try:
            # CPU stats
            cpu_percent = psutil.cpu_percent(interval=0.1)
            cpu_count = psutil.cpu_count()
            
            # Memory stats
            memory = psutil.virtual_memory()
            memory_percent = memory.percent
            memory_used_gb = memory.used / (1024 ** 3)
            memory_total_gb = memory.total / (1024 ** 3)
            
            # GPU stats (if available)
            gpu_stats = self._get_gpu_stats()
            
            return {
                "cpu_percent": cpu_percent,
                "cpu_count": cpu_count,
                "memory_percent": memory_percent,
                "memory_used_gb": memory_used_gb,
                "memory_total_gb": memory_total_gb,
                "gpu_stats": gpu_stats,
            }
        except Exception as e:
            Logger.warning(f"Failed to get system stats: {e}")
            return {}
    
    def _get_gpu_stats(self) -> Dict:
        """Get GPU usage statistics (if CUDA available)"""
        try:
            import torch
            if not torch.cuda.is_available():
                return {}
            
            device_count = torch.cuda.device_count()
            gpu_stats = {}
            
            for i in range(device_count):
                memory_allocated = torch.cuda.memory_allocated(i) / (1024 ** 3)
                memory_reserved = torch.cuda.memory_reserved(i) / (1024 ** 3)
                memory_max_allocated = torch.cuda.max_memory_allocated(i) / (1024 ** 3)
                
                # Get total GPU memory
                try:
                    total_memory = torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)
                    memory_percent = (memory_allocated / total_memory * 100) if total_memory > 0 else 0
                except:
                    total_memory = 0
                    memory_percent = 0
                
                gpu_stats[f"gpu_{i}"] = {
                    "allocated_gb": memory_allocated,
                    "reserved_gb": memory_reserved,
                    "max_allocated_gb": memory_max_allocated,
                    "total_gb": total_memory,
                    "memory_percent": memory_percent,
                }
            
            return gpu_stats
        except Exception:
            return {}
    
    def log_stats(self, phase: str = "total"):
        """Log statistics in a formatted way
        
        Args:
            phase: "think", "answer", or "total"
        """
        if phase == "think":
            stats = self.get_think_stats()
            if stats:
                Logger.info(
                    f"[{self.name}] Thinking phase: {stats['duration']:.1f}s, "
                    f"{stats['token_count']} tokens, {stats['tokens_per_second']:.1f} tokens/s"
                )
        elif phase == "answer":
            stats = self.get_answer_stats()
            if stats:
                Logger.info(
                    f"[{self.name}] Answer phase: {stats['duration']:.1f}s, "
                    f"{stats['token_count']} tokens, {stats['tokens_per_second']:.1f} tokens/s"
                )
        elif phase == "total":
            stats = self.get_total_stats()
            if stats:
                Logger.success(
                    f"[{self.name}] Total: {stats['duration']:.1f}s, "
                    f"{stats['token_count']} tokens ({stats['think_tokens']} think + {stats['answer_tokens']} answer), "
                    f"{stats['tokens_per_second']:.1f} tokens/s"
                )
        
        sys_stats = self.get_system_stats()
        if sys_stats:
            msg = f"[{self.name}] Resources: CPU {sys_stats.get('cpu_percent', 0):.1f}%, " \
                  f"Memory {sys_stats.get('memory_percent', 0):.1f}% " \
                  f"({sys_stats.get('memory_used_gb', 0):.1f}/{sys_stats.get('memory_total_gb', 0):.1f}GB)"
            
            if sys_stats.get('gpu_stats'):
                gpu_msg = "; GPU: "
                for gpu_name, gpu_data in sys_stats['gpu_stats'].items():
                    gpu_msg += (f"{gpu_name} {gpu_data['allocated_gb']:.1f}/"
                               f"{gpu_data['total_gb']:.1f}GB ({gpu_data['memory_percent']:.1f}%)")
                msg += gpu_msg
            
            Logger.info(msg)
    
    def log_streaming_stats(self, force: bool = False):
        """Log streaming performance statistics at intervals"""
        current_time = time.time()
        if not force and self.last_stat_time and (current_time - self.last_stat_time) < 5.0:
            return  # Only log every 5 seconds
        
        self.last_stat_time = current_time
        self.log_stats("total")

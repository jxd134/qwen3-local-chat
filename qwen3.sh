#!/bin/bash
# Qwen3 Web Chat - Quick Start Wrapper Script
# 在 Windows 中运行: bash qwen3.sh [command] [options]
# 或在 WSL 中直接运行: bash qwen3.sh [command]

# 获取脚本所在目录
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# 虚拟环境路径
VENV_DIR="$HOME/.venvs/qwen3"
PYTHON_BIN="$VENV_DIR/bin/python"

# 检查虚拟环境是否存在
if [[ ! -f "$PYTHON_BIN" ]]; then
    echo "❌ Virtual environment not found at: $VENV_DIR"
    echo "Run: bash qwen3.sh setup-venv"
    exit 1
fi

# 显示帮助信息
if [[ -z "$1" ]]; then
    cat << 'EOF'

======================================
  Qwen3 Web Chat Quick Start (WSL)
======================================

Usage: bash qwen3.sh [command] [options]

Commands:
  setup-venv      - Setup virtual environment
  check           - Check environment
  start           - Start Chainlit UI (background, port 5000)
  start-fg        - Start Chainlit UI (foreground)
  stop            - Stop server
  restart         - Restart server
  status          - Show status

Examples:
  bash qwen3.sh setup-venv
  bash qwen3.sh start                         # Chainlit UI, port 5000
  bash qwen3.sh start-fg                      # Chainlit UI, foreground
  bash qwen3.sh status
  bash qwen3.sh start --port 8080 --model Qwen/Qwen3-14B

EOF
    exit 0
fi

# 快捷命令映射
case "$1" in
    setup-venv)
        "$PYTHON_BIN" "$SCRIPT_DIR/scripts/cli.py" setup venv
        ;;
    check)
        "$PYTHON_BIN" "$SCRIPT_DIR/scripts/cli.py" setup check
        ;;
    start)
        shift
        "$PYTHON_BIN" "$SCRIPT_DIR/scripts/cli.py" serve start "$@"
        ;;
    start-fg)
        shift
        "$PYTHON_BIN" "$SCRIPT_DIR/scripts/cli.py" serve start --foreground "$@"
        ;;
    stop)
        "$PYTHON_BIN" "$SCRIPT_DIR/scripts/cli.py" serve stop
        ;;
    restart)
        shift
        "$PYTHON_BIN" "$SCRIPT_DIR/scripts/cli.py" serve restart "$@"
        ;;
    status)
        "$PYTHON_BIN" "$SCRIPT_DIR/scripts/cli.py" serve status
        ;;
    *)
        # 直接传递给 cli.py
        "$PYTHON_BIN" "$SCRIPT_DIR/scripts/cli.py" "$@"
        ;;
esac


# Qwen3 Web Chat

基于 Qwen3 大语言模型的 Web 聊天应用，使用 Chainlit 构建现代化聊天界面。

## 功能特性

- 🤖 **Qwen3 模型支持**：支持 Qwen3-8B 等模型，支持 4-bit 量化
- 💬 **流式输出**：实时显示模型生成的思考过程和回答
- 📝 **会话历史**：支持会话持久化，可恢复历史对话
- 🔐 **用户认证**：简单的密码认证机制
- 🎨 **现代化界面**：基于 Chainlit 的响应式 Web UI
- 📊 **性能监控**：实时显示 token 生成速度和性能指标

## 项目结构

```
.
├── .env                    # 环境变量配置（已加入 .gitignore）
├── .gitignore              # Git 忽略文件配置
├── chainlit.md             # Chainlit 欢迎页面（英文）
├── chainlit.zh-CN.md       # Chainlit 欢迎页面（中文）
├── qwen3.sh                # WSL 快速启动脚本
├── requirements.txt        # Python 依赖
├── scripts/
│   ├── cli.py              # 统一命令行入口
│   ├── serve/              # 服务相关
│   │   ├── chainlit_app.py # Chainlit 应用主文件
│   │   ├── server.py       # 核心推理逻辑
│   │   └── server_manager.py # 服务管理
│   ├── setup/              # 环境设置
│   │   ├── check_env.py    # 环境检查
│   │   └── install_venv.py # 虚拟环境安装
│   └── utils/              # 工具模块
│       ├── config.py       # 配置管理
│       └── logger.py       # 日志和性能监控
└── .chainlit/              # Chainlit 配置
    └── config.toml         # Chainlit 配置文件
```

## 快速开始

### 环境要求

- Python 3.8+
- CUDA（推荐，用于 GPU 加速）
- 足够的磁盘空间（用于模型下载）

### 安装步骤

1. **克隆项目**
```bash
git clone <repository-url>
cd wsl
```

2. **设置虚拟环境**
```bash
python scripts/cli.py setup venv
```

3. **检查环境**
```bash
python scripts/cli.py setup check
```

4. **启动服务**
```bash
python scripts/cli.py serve start
```

5. **访问应用**

打开浏览器访问：`http://localhost:5000`

默认登录凭据：
- 用户名：`admin`
- 密码：`admin`

## 使用说明

### 命令行工具

项目提供了统一的命令行工具 `scripts/cli.py`：

```bash
# 环境设置
python scripts/cli.py setup venv      # 创建虚拟环境
python scripts/cli.py setup check     # 检查环境

# 服务管理
python scripts/cli.py serve start     # 启动服务（后台运行）
python scripts/cli.py serve start --foreground  # 前台运行
python scripts/cli.py serve stop      # 停止服务
python scripts/cli.py serve restart   # 重启服务
python scripts/cli.py serve status    # 查看状态

# 高级选项
python scripts/cli.py serve start --port 8080 --model Qwen/Qwen3-14B
```

### WSL 快速启动

在 WSL 环境中，可以使用 `qwen3.sh` 脚本：

```bash
bash qwen3.sh setup-venv    # 设置虚拟环境
bash qwen3.sh check         # 检查环境
bash qwen3.sh start         # 启动服务
bash qwen3.sh start-fg      # 前台启动
bash qwen3.sh stop          # 停止服务
bash qwen3.sh status        # 查看状态
```

## 配置说明

### 环境变量

在 `.env` 文件中配置（该文件已加入 `.gitignore`）：

```env
# Chainlit 认证密钥（必需）
CHAINLIT_AUTH_SECRET=your-secret-key-here

# 模型名称（可选，默认 Qwen/Qwen3-8B）
QWEN3_MODEL=Qwen/Qwen3-8B
```

### 修改配置

编辑 `scripts/utils/config.py` 可以修改默认配置：

- `DEFAULT_MODEL`：默认模型名称
- `MAX_NEW_TOKENS`：最大生成 token 数
- `HF_ENDPOINT`：HuggingFace 镜像地址
- `PYPI_MIRROR`：PyPI 镜像地址

## 安全注意事项

⚠️ **重要提示**：

1. **`.env` 文件已加入 `.gitignore`**，不会被上传到 GitHub
2. **硬编码的认证凭据**：在 `scripts/serve/chainlit_app.py` 第 121 行存在硬编码的 `("admin", "admin")` 认证凭据，建议在生产环境中替换为更安全的认证机制（如数据库验证、OAuth 等）
3. **会话数据库**：默认存储在 `~/.qwen3_chainlit.db`，请确保该文件的访问权限设置正确
4. **端口配置**：默认端口 5000，生产环境建议修改并配置防火墙规则

## 依赖项

主要依赖项（详见 `requirements.txt`）：

- `torch>=2.1.0` - PyTorch 深度学习框架
- `transformers>=4.43.0` - HuggingFace Transformers
- `accelerate>=0.30.0` - 模型加速
- `bitsandbytes>=0.42.0` - 4-bit 量化支持
- `chainlit>=2.9.6` - Web UI 框架
- `aiosqlite>=0.19.0` - 异步 SQLite 驱动
- `sqlalchemy>=2.0.0` - SQL 工具包
- `psutil>=5.10.0` - 系统监控

## 故障排除

### 模型加载失败

- 检查网络连接和 HuggingFace 镜像配置
- 确保有足够的磁盘空间
- 检查 CUDA 是否可用（如使用 GPU）

### 服务无法启动

- 检查端口是否被占用
- 查看日志文件：`tail -f logs/qwen3_web.log`
- 确认虚拟环境已正确创建

### 认证失败

- 检查 `.env` 文件中的 `CHAINLIT_AUTH_SECRET` 是否配置
- 确认用户名和密码正确

## 许可证

本项目遵循相关开源许可证。

## 贡献

欢迎提交 Issue 和 Pull Request！

## 致谢

- [Qwen](https://github.com/QwenLM/Qwen) - 通义千问大语言模型
- [Chainlit](https://github.com/Chainlit/chainlit) - LLM 应用构建框架
- [HuggingFace](https://huggingface.co/) - 模型和工具库

#!/usr/bin/env python3
"""
Chainlit frontend for Qwen3 Web Chat
复用 server.py 中的推理、解析、SQLite 会话逻辑，补充流式输出。

启动方式（通过 cli.py 或 qwen3.sh 封装）：
  chainlit run scripts/serve/chainlit_app.py --host 0.0.0.0 --port 8000
"""
import os

# ============= 内存优化环境变量 =============
# 启用 PyTorch CUDA 内存扩展段，改善碎片化问题
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import asyncio
import re
import sys
import time
import threading
from pathlib import Path
from typing import List, Dict, Generator

# 确保 scripts/ 在导入路径中
sys.path.insert(0, str(Path(__file__).parent.parent))

import chainlit as cl
from chainlit.data.sql_alchemy import SQLAlchemyDataLayer
from transformers import TextIteratorStreamer

import serve.server as srv
from utils.config import Config
from utils.logger import Logger, PerformanceMonitor

log = Logger


# ── Chainlit 数据持久化（历史会话）──────────────────────────────────────────────


def _init_chainlit_db():
    """确保 Chainlit 数据层所需的 SQLite 表已创建。
    SQLAlchemyDataLayer 本身不建表（设计面向已有 PostgreSQL schema），
    因此需要在应用启动前用 sqlite3 手动初始化。
    """
    import sqlite3

    db_path = str(Config.CHAINLIT_DB_PATH)
    log.info(f"初始化 Chainlit 数据库: {db_path}")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            "id"         TEXT PRIMARY KEY,
            "identifier" TEXT NOT NULL UNIQUE,
            "metadata"   TEXT NOT NULL,
            "createdAt"  TEXT
        );

        CREATE TABLE IF NOT EXISTS threads (
            "id"             TEXT PRIMARY KEY,
            "createdAt"      TEXT,
            "name"           TEXT,
            "userId"         TEXT,
            "userIdentifier" TEXT,
            "tags"           TEXT,
            "metadata"       TEXT,
            FOREIGN KEY ("userId") REFERENCES users("id") ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS steps (
            "id"            TEXT PRIMARY KEY,
            "name"          TEXT NOT NULL,
            "type"          TEXT NOT NULL,
            "threadId"      TEXT NOT NULL,
            "parentId"      TEXT,
            "streaming"     BOOLEAN NOT NULL DEFAULT 0,
            "waitForAnswer" BOOLEAN,
            "isError"       BOOLEAN,
            "metadata"      TEXT,
            "tags"          TEXT,
            "input"         TEXT,
            "output"        TEXT,
            "createdAt"     TEXT,
            "command"       TEXT,
            "start"         TEXT,
            "end"           TEXT,
            "generation"    TEXT,
            "showInput"     TEXT,
            "language"      TEXT,
            "indent"        INT,
            "defaultOpen"   BOOLEAN,
            FOREIGN KEY ("threadId") REFERENCES threads("id") ON DELETE CASCADE
        );
    """
    )

    conn.commit()
    conn.close()
    log.success("Chainlit 数据库表已就绪")


# 模块加载时立即建表，确保 data_layer 首次被调用前表已存在
_init_chainlit_db()


@cl.data_layer
def get_data_layer():
    """使用 SQLAlchemy + aiosqlite 将 Chainlit 会话持久化到本地 SQLite。"""
    db_url = f"sqlite+aiosqlite:///{Config.CHAINLIT_DB_PATH}"
    return SQLAlchemyDataLayer(conninfo=db_url)


# ── 认证（Chainlit 历史会话需要认证才能按用户区分）──────────────────────────────


@cl.password_auth_callback
def auth_callback(username: str, password: str):
    """简单密码认证。可按需替换为数据库校验。"""
    if (username, password) == ("admin", "admin"):
        return cl.User(
            identifier="admin",
            metadata={"role": "admin", "provider": "credentials"},
        )
    return None


# ── 恢复历史会话 ────────────────────────────────────────────────────────────────


@cl.on_chat_resume
async def on_chat_resume(thread):
    """用户从历史会话列表点击恢复时触发，重建内存中的消息上下文。"""
    log.info(f"恢复历史会话: {thread.get('id', 'unknown')}")
    messages = []
    for step in thread.get("steps", []):
        if step["type"] == "user_message":
            # 用户消息的内容可能在 input 或 output 字段中，尝试两者
            content = step.get("output") or step.get("input") or ""
            if content:  # 只有在有内容时才添加
                messages.append({"role": "user", "content": content})
            else:
                log.warning("用户消息缺少内容，跳过")
        elif step["type"] == "assistant_message":
            # 助手消息的内容应该在 output 字段中
            content = step.get("output") or step.get("input") or ""
            if content:  # 只有在有内容时才添加
                messages.append({"role": "assistant", "content": content})
            else:
                log.warning("助手消息缺少内容，跳过")
    cl.user_session.set("messages", messages)
    log.info(f"已恢复 {len(messages)} 条消息到内存上下文")


# ── 模型生命周期 ────────────────────────────────────────────────────────────────


def _ensure_model() -> bool:
    """如果模型尚未加载则加载；返回是否成功。"""
    if srv.model is not None:
        log.info("模型已加载，跳过初始化")
        return True
    model_name = os.environ.get("QWEN3_MODEL", Config.DEFAULT_MODEL)
    log.info(f"开始加载模型: {model_name}")
    try:
        srv.init_model(model_name)
        if srv.model is not None:
            log.success(f"模型加载成功: {model_name}")
        else:
            log.error("模型加载后仍为 None")
        return srv.model is not None
    except Exception as e:
        log.error(f"模型加载失败: {e}")
        srv.cleanup_model()
        return False


# ── 流式生成 ────────────────────────────────────────────────────────────────────

# Qwen3 特殊 token，需要从输出中过滤（但保留 <think>/</ think>）
_STRIP_SPECIAL = re.compile(r"<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>")


def _stream_tokens(messages: List[Dict]) -> Generator[str, None, None]:
    """
    使用 TextIteratorStreamer 逐 token 生成，在独立线程中跑 model.generate。
    yields str tokens.
    """
    import torch

    chat_messages = [{"role": "system", "content": "You are a helpful assistant."}]
    chat_messages.extend(messages)

    if hasattr(srv.tokenizer, "apply_chat_template"):
        prompt_text = srv.tokenizer.apply_chat_template(
            chat_messages, tokenize=False, add_generation_prompt=True
        )
    else:
        prompt_text = "\n".join(f"{m['role']}: {m['content']}" for m in chat_messages)
        prompt_text += "\nassistant:"

    log.info(f"Prompt 长度: {len(prompt_text)} 字符")

    inputs = srv.tokenizer(prompt_text, return_tensors="pt").to(srv.model.device)
    input_len = inputs["input_ids"].shape[-1]
    log.info(f"输入 token 数: {input_len}")

    # ── 关键修复: skip_special_tokens=False ──
    # Qwen3 将 <think>/</ think> 注册为 special tokens，
    # 若 skip_special_tokens=True 会导致这些 tag 被过滤，
    # 使得流式解析永远检测不到 </think>，看不到回答。
    streamer = TextIteratorStreamer(
        srv.tokenizer, skip_prompt=True, skip_special_tokens=False, timeout=60.0
    )

    # 收集所有可能的 eos token id（含 <|im_end|> 等）
    eos_ids = srv.tokenizer.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    im_end_token = srv.tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_token, int) and im_end_token not in eos_ids:
        eos_ids.append(im_end_token)
    log.info(f"eos_token_ids: {eos_ids}")

    gen_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=Config.MAX_NEW_TOKENS,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        eos_token_id=eos_ids,
    )

    thread = threading.Thread(target=srv.model.generate, kwargs=gen_kwargs, daemon=True)
    thread.start()
    log.info("生成线程已启动，开始流式输出…")

    token_count = 0
    for token in streamer:
        # 过滤掉 <|im_end|> 等非 think 类特殊 token
        cleaned = _STRIP_SPECIAL.sub("", token)
        if cleaned:
            token_count += 1
            yield cleaned

    thread.join()
    log.info(f"生成完成，共输出 {token_count} 个有效 token 片段")


# ── Chainlit 钩子 ───────────────────────────────────────────────────────────────


@cl.on_chat_start
async def on_chat_start():
    """用户打开新会话时触发：首次加载模型。"""
    log.info("新会话开始")
    cl.user_session.set("messages", [])

    if srv.model is None:
        loading = cl.Message(content="⏳ 正在加载模型，请稍候…")
        await loading.send()
        success = await cl.make_async(_ensure_model)()
        content = (
            "✅ 模型加载完成，开始对话吧！"
            if success
            else "❌ 模型加载失败，请检查日志。"
        )
        loading.content = content
        await loading.update()
    else:
        log.info("模型已就绪，跳过加载")


@cl.on_message
async def on_message(message: cl.Message):
    """
    处理用户消息：
      1. 流式展示思考过程（Step）
      2. 流式展示答案（Message）
      3. 显示性能统计（Step）
      4. 持久化到 SQLite
    """
    if srv.model is None:
        await cl.make_async(_ensure_model)()
        if srv.model is None:
            await cl.Message(content="❌ 模型未就绪，请重启服务。").send()
            return

    messages: List[Dict] = list(cl.user_session.get("messages", []))

    user_text = message.content.strip()
    messages.append({"role": "user", "content": user_text})
    log.info(f"收到用户消息: {user_text[:80]}{'…' if len(user_text) > 80 else ''}")

    raw_chunks: List[str] = []
    think_done = False
    answer_started = False
    t_start = time.time()

    # ── 性能监控 ──
    perf_monitor = PerformanceMonitor("Generation")
    perf_monitor.start()
    perf_monitor.mark_think_start()

    # ── 1. 创建思考过程 Step（先创建，后续流式更新）──
    think_step = cl.Step(name="💭 思考过程", type="tool")
    await think_step.send()

    # ── 2. 创建答案 Message（初始为空，检测到 </think> 后开始流式更新）──
    answer_msg = cl.Message(content="")

    # ── 3. 流式处理 token ──
    for token in _stream_tokens(messages):
        raw_chunks.append(token)
        perf_monitor.record_token(is_think=not think_done)
        joined = "".join(raw_chunks)

        if not think_done:
            # 仍在思考阶段，检测 </think>
            end_match = re.search(r"</think>", joined, re.IGNORECASE)
            if end_match:
                # 检测到思考结束
                think_done = True
                perf_monitor.mark_think_end()
                perf_monitor.mark_answer_start()
                elapsed = time.time() - t_start
                log.info(f"检测到 </think>，思考阶段耗时 {elapsed:.1f}s")

                # 提取完整思考内容并更新 Step
                think_match = re.search(
                    r"<think>(.*?)</think>", joined, re.DOTALL | re.IGNORECASE
                )
                if think_match:
                    think_step.output = think_match.group(1).strip()
                else:
                    think_step.output = "（无法提取思考内容）"
                await think_step.update()

                # 开始发送答案消息（先发送空消息，后续流式更新）
                await answer_msg.send()
                answer_started = True
            else:
                # 仍在思考中，流式更新思考内容
                think_start = re.search(
                    r"<think>(.*)", joined, re.DOTALL | re.IGNORECASE
                )
                if think_start:
                    partial_think = think_start.group(1).strip()
                    if partial_think:
                        think_step.output = partial_think
                        await think_step.update()
                await asyncio.sleep(0)
        else:
            # 思考完成，流式输出答案
            if not answer_started:
                await answer_msg.send()
                answer_started = True

            # 从 token 中过滤特殊标记后流式发送
            cleaned_token = _STRIP_SPECIAL.sub("", token)
            if cleaned_token:
                await answer_msg.stream_token(cleaned_token)

        if Config.ENABLE_RESOURCE_MONITORING and think_done:
            perf_monitor.log_streaming_stats()

    perf_monitor.mark_answer_end()

    # ── 4. 确保答案内容正确（最终解析） ──
    raw_full = "".join(raw_chunks)
    raw_full = _STRIP_SPECIAL.sub("", raw_full)
    elapsed_total = time.time() - t_start
    log.info(f"流式生成结束，总耗时 {elapsed_total:.1f}s")

    think_content, clean_answer = srv.parse_response(raw_full)
    log.info(f"思考内容长度: {len(think_content)} 字符")
    log.info(f"答案长度: {len(clean_answer)} 字符")

    # 如果没有检测到思考过程，补充处理
    if not think_done:
        think_step.output = think_content or "（无思考过程）"
        await think_step.update()
        if not answer_started:
            answer_msg.content = clean_answer or "（空回答）"
            await answer_msg.send()

    # 最终确保答案内容正确（修正可能的流式累积误差）
    if answer_started and clean_answer:
        answer_msg.content = clean_answer
        await answer_msg.update()

    # 保存多轮上下文
    messages.append({"role": "assistant", "content": clean_answer})
    cl.user_session.set("messages", messages)

    # ── 3. 显示性能统计 ──
    perf_monitor.log_stats("total")

    # 创建性能统计 Step
    think_stats = perf_monitor.get_think_stats()
    answer_stats = perf_monitor.get_answer_stats()
    total_stats = perf_monitor.get_total_stats()
    sys_stats = perf_monitor.get_system_stats()

    perf_lines = ["⚡ **性能统计**\n\n"]

    if think_stats:
        perf_lines.append(
            f"**思考阶段**: {think_stats['duration']:.2f}s, "
            f"{think_stats['token_count']} tokens, "
            f"{think_stats['tokens_per_second']:.1f} tokens/s\n\n"
        )

    if answer_stats:
        perf_lines.append(
            f"**回答阶段**: {answer_stats['duration']:.2f}s, "
            f"{answer_stats['token_count']} tokens, "
            f"{answer_stats['tokens_per_second']:.1f} tokens/s\n\n"
        )

    if total_stats:
        perf_lines.append(
            f"**总计**: {total_stats['duration']:.2f}s, "
            f"{total_stats['token_count']} tokens, "
            f"{total_stats['tokens_per_second']:.1f} tokens/s\n\n"
        )

    if sys_stats:
        perf_lines.append(f"**系统资源**\n")
        perf_lines.append(
            f"CPU: {sys_stats.get('cpu_percent', 0):.1f}%, "
            f"Memory: {sys_stats.get('memory_percent', 0):.1f}% "
            f"({sys_stats.get('memory_used_gb', 0):.1f}GB/{sys_stats.get('memory_total_gb', 0):.1f}GB)\n"
        )

        if sys_stats.get("gpu_stats"):
            for gpu_name, gpu_data in sys_stats["gpu_stats"].items():
                perf_lines.append(
                    f"{gpu_name}: {gpu_data['allocated_gb']:.1f}/{gpu_data['total_gb']:.1f}GB "
                    f"({gpu_data['memory_percent']:.1f}%)\n"
                )

    perf_step = cl.Step(name="📊 性能统计", type="tool")
    perf_step.output = "".join(perf_lines)
    await perf_step.send()

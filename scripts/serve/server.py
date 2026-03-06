#!/usr/bin/env python3
"""
Qwen3 Core Library – model inference, session storage, response parsing.
Used by chainlit_app.py (Chainlit web UI).
"""
import os
import re
import sqlite3
from datetime import datetime
from typing import List, Dict, Tuple, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Global model state
model = None
tokenizer = None
db_path = None


def init_app(db_file_path: str):
    """Initialize Flask app with database path"""
    global db_path
    db_path = db_file_path
    init_database()


def init_database():
    """Initialize SQLite database"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            name TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)
    # Migration: add name column if it doesn't exist yet
    try:
        cursor.execute("ALTER TABLE sessions ADD COLUMN name TEXT")
    except Exception:
        pass  # Column already exists
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES sessions(session_id)
        )
    """)
    
    conn.commit()
    conn.close()


def init_model(model_name: str):
    """Initialize model and tokenizer with 4-bit quantization"""
    global model, tokenizer
    
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        quantization_config=quant_config,
        device_map="auto",
    )


def cleanup_model():
    """Clean up model from memory"""
    global model, tokenizer
    if model is not None:
        del model
    if tokenizer is not None:
        del tokenizer
    model = None
    tokenizer = None
    torch.cuda.empty_cache()


def parse_response(raw_response: str) -> Tuple[str, str]:
    """Extract <think> content and the actual clean answer.
    Handles: closed tags, unclosed tags, case-insensitive tags.
    Also filters out Qwen3 special tokens (<|im_start|>, <|im_end|>, <|endoftext\|>).
    Returns (think_content, clean_answer).
    """
    # 过滤 Qwen3 特殊标记（处理完整标记和部分残留）
    _STRIP_SPECIAL = re.compile(r'<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>')
    raw_response = _STRIP_SPECIAL.sub('', raw_response)
    
    # Case 1: properly closed <think>
    think_match = re.search(r'<think>(.*?)</think>', raw_response, re.DOTALL | re.IGNORECASE)
    if think_match:
        think_content = think_match.group(1).strip()
        clean_answer = re.sub(r'<think>.*?</think>', '', raw_response,
                              flags=re.DOTALL | re.IGNORECASE).strip()
        return think_content, clean_answer

    # Case 2: unclosed <think> (model still outputting thinking, or malformed)
    unclosed_match = re.match(r'\s*<think>', raw_response, re.DOTALL | re.IGNORECASE)
    if unclosed_match:
        think_content = unclosed_match.group(1).strip()
        return think_content, ''

    # Case 3: no think block at all
    return '', raw_response.strip()


def save_session(session_id: str, messages: List[Dict], name: Optional[str] = None):
    """Save session to SQLite database"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    now = datetime.now().isoformat()
    
    cursor.execute("SELECT session_id FROM sessions WHERE session_id = ?", (session_id,))
    if cursor.fetchone():
        if name:
            cursor.execute(
                "UPDATE sessions SET updated_at = ?, name = ? WHERE session_id = ?",
                (now, name, session_id)
            )
        else:
            cursor.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id)
            )
        cursor.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
    else:
        cursor.execute(
            "INSERT INTO sessions (session_id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (session_id, name, now, now)
        )
    
    for msg in messages:
        cursor.execute(
            "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (session_id, msg["role"], msg["content"], now)
        )
    
    conn.commit()
    conn.close()


def load_session(session_id: str) -> List[Dict]:
    """Load session from database"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute(
        "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id ASC",
        (session_id,)
    )
    
    messages = [{"role": row[0], "content": row[1]} for row in cursor.fetchall()]
    conn.close()
    return messages


def delete_session(session_id: str):
    """Delete a session and its messages from the database"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
    cursor.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
    conn.commit()
    conn.close()


def list_sessions() -> List[Dict]:
    """List all sessions"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT 
            s.session_id,
            s.name,
            s.created_at,
            COUNT(m.id) as message_count
        FROM sessions s
        LEFT JOIN messages m ON s.session_id = m.session_id
        GROUP BY s.session_id
        ORDER BY s.updated_at DESC
    """)
    
    sessions = []
    for row in cursor.fetchall():
        sessions.append({
            "id": row[0],
            "name": row[1],
            "created_at": row[2],
            "message_count": row[3],
        })
    
    conn.close()
    return sessions


def generate_response(messages: List[Dict], max_new_tokens: int = 256, temperature: float = 0.7) -> str:
    """Generate AI response"""
    chat_messages = [{"role": "system", "content": "You are a helpful assistant."}]
    chat_messages.extend(messages)
    
    if hasattr(tokenizer, "apply_chat_template"):
        prompt_text = tokenizer.apply_chat_template(
            chat_messages, tokenize=False, add_generation_prompt=True
        )
    else:
        prompt_text = "\n".join([f"{m['role']}: {m['content']}" for m in chat_messages])
        prompt_text += "\nassistant:"
    
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return answer.strip()

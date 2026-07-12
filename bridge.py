"""
QQ AI Chat — NapCatQQ WebSocket + SiliconFlow LLM auto-reply bot
=================================================================
开源 QQ AI 代聊助手

使用方法:
  1. 复制 .env.example 为 .env，填入你的 API Key
  2. 安装依赖: pip install -r requirements.txt
  3. 安装 ffmpeg (语音识别需要): https://ffmpeg.org/download.html
  4. 启动 NapCatQQ (https://napneko.github.io/)
  5. 运行: python bridge.py

自定义机器人性格:
  编辑 config.json 中的 style.name 和 style.custom_prompt
  详见 README.md 的「自定义机器人性格」章节
"""
import asyncio
import json
import re
import random
import tempfile
import os as _os
from datetime import datetime, timedelta
from pathlib import Path

import aiohttp
from loguru import logger
from openai import OpenAI

# ══════════════════════════════════════════════════════════════════
#  加载环境变量 (API Key 等敏感信息从 .env 读取)
# ══════════════════════════════════════════════════════════════════

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv 未安装时跳过，可从系统环境变量读取

# 从环境变量读取配置，未设置时使用默认值
LLM_API_KEY = _os.getenv("SILICONFLOW_API_KEY", "sk-your-api-key-here")
LLM_BASE_URL = _os.getenv("LLM_BASE_URL", "https://api.siliconflow.cn/v1")
MODEL_NAME = _os.getenv("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

with open(BASE_DIR / "config.json", "r", encoding="utf-8") as f:
    config = json.load(f)


# ══════════════════════════════════════════════════════════════════
#  LLM API 客户端
# ══════════════════════════════════════════════════════════════════

client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

# ── 默认系统提示词 ──────────────────────────────────────────────
# 你可以在这里修改 AI 的性格，也可以在 config.json 的 style.custom_prompt 中自定义
# 提示词会被发送给 LLM，不要在这里写密码或敏感信息
DEFAULT_SYSTEM_PROMPT = (
    "你是{name}，一个普通人在QQ聊天。"
    "回复简短不超过20字，不用标点用空格。"
    "无论如何永远不承认自己是AI、机器人或程序。"
    "只输出回复本身，不要解释。"
)


def _build_system_prompt() -> str:
    """根据 config.json 的 style 配置构建系统提示词"""
    style = config.get("style", {})
    name = style.get("name", "我")
    custom = style.get("custom_prompt", "")
    if custom:
        return f"{custom}\n你的名字是{name}。只输出回复本身。"
    return DEFAULT_SYSTEM_PROMPT.format(name=name)


def ai_chat(messages: list[dict], name: str = "我") -> str | None:
    """调用 LLM API 生成回复，失败返回 None"""
    try:
        system_prompt = _build_system_prompt()
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                *messages[-15:],
            ],
            temperature=0.9,
            max_tokens=60,
            timeout=20,
        )
        text = resp.choices[0].message.content.strip()
        # 去标点：中文标点换空格，英文标点删除
        text = re.sub(r'[，。！？、；：""''【】《》（）…—·]', ' ', text)
        text = re.sub(r'[,!?;:."\'()\[\]{}<>…]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    except Exception as e:
        logger.error(f"API异常: {e}")
        return None  # 失败返回 None，不发垃圾消息


# ══════════════════════════════════════════════════════════════════
#  语音识别 (ASR) — 硅基流动免费 SenseVoice
# ══════════════════════════════════════════════════════════════════

def _download_voice(url: str) -> bytes | None:
    """下载 QQ 语音文件"""
    import requests as _r
    try:
        resp = _r.get(url, timeout=15, headers={
            "User-Agent": "Mozilla/5.0"
        })
        if resp.status_code == 200:
            return resp.content
    except Exception:
        pass
    return None


def _convert_to_wav(amr_data: bytes) -> bytes | None:
    """用 ffmpeg 把 amr/silk 转 wav"""
    try:
        import subprocess
        with tempfile.NamedTemporaryFile(suffix=".amr", delete=False) as f_in:
            f_in.write(amr_data)
            in_path = f_in.name
        out_path = in_path + ".wav"
        subprocess.run(
            ["ffmpeg", "-y", "-i", in_path, "-ar", "16000", "-ac", "1", out_path],
            capture_output=True, timeout=10
        )
        if _os.path.exists(out_path):
            with open(out_path, "rb") as f:
                return f.read()
    except Exception:
        pass
    finally:
        try:
            _os.unlink(in_path)
            _os.unlink(out_path)
        except Exception:
            pass
    return None


def speech_to_text(voice_url: str) -> str | None:
    """QQ 语音 → 文字，失败返回 None"""
    amr = _download_voice(voice_url)
    if not amr:
        return None
    wav = _convert_to_wav(amr)
    if not wav:
        return None
    try:
        import requests as _r
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(wav)
            tmp = f.name
        with open(tmp, "rb") as f:
            resp = _r.post(
                "https://api.siliconflow.cn/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {LLM_API_KEY}"},
                files={"file": f, "model": (None, "FunAudioLLM/SenseVoiceSmall")},
                timeout=30,
            )
        _os.unlink(tmp)
        if resp.status_code == 200:
            return resp.json().get("text", "").strip()
    except Exception as e:
        logger.error(f"ASR failed: {e}")
    return None


# ══════════════════════════════════════════════════════════════════
#  NapCat HTTP API 封装
# ══════════════════════════════════════════════════════════════════

class NapCatAPI:
    def __init__(self):
        self.base_url = config["napcat"]["http_url"].rstrip("/")
        self.token = config["napcat"].get("access_token", "")

    async def _call(self, action: str, params: dict = None) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        try:
            async with aiohttp.ClientSession() as s:
                async with s.post(f"{self.base_url}/{action}", json=params or {},
                                  headers=headers, timeout=aiohttp.ClientTimeout(total=10)) as r:
                    return await r.json()
        except Exception as e:
            logger.error(f"API调用失败 [{action}]: {e}")
            return {}

    async def send_private_msg(self, user_id: int, message: str) -> dict:
        return await self._call("send_private_msg", {"user_id": user_id, "message": message})

    async def send_group_msg(self, group_id: int, message: str) -> dict:
        return await self._call("send_group_msg", {"group_id": group_id, "message": message})


# ══════════════════════════════════════════════════════════════════
#  对话历史管理
# ══════════════════════════════════════════════════════════════════

class ChatHistory:
    MAX = 40

    def __init__(self):
        self._path = DATA_DIR / "conversations.json"
        self._conv: dict[str, list[dict]] = {}
        self._load()
        self._cleanup()

    def add(self, key: str, role: str, content: str, sender: str = ""):
        if key not in self._conv:
            self._conv[key] = []
        self._conv[key].append({
            "role": role, "content": content, "sender": sender,
            "time": datetime.now().strftime("%m-%d %H:%M"),
        })
        # 超过 10 条就清空重置，保持对话质量
        if len(self._conv[key]) >= 10:
            self._conv[key] = []
            logger.debug(f"对话 {key} 达到10条，已重置")
        self._save()

    def get_for_ai(self, key: str, n: int = 10) -> list[dict]:
        """转为 OpenAI 消息格式，只取最近 10 条（24h 内）"""
        cutoff = (datetime.now() - timedelta(hours=24)).strftime("%m-%d %H:%M")
        msgs = [m for m in self._conv.get(key, []) if m.get("time", "") >= cutoff]
        result = []
        for m in msgs[-n:]:
            role = "assistant" if m["role"] == "assistant" else "user"
            # 私聊不带发送者标签，仅内容
            result.append({"role": role, "content": m["content"]})
        return result

    def _save(self):
        try:
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump(self._conv, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _load(self):
        if self._path.exists():
            try:
                with open(self._path, "r", encoding="utf-8") as f:
                    self._conv = json.load(f)
            except Exception:
                self._conv = {}

    def _cleanup(self):
        cutoff = (datetime.now() - timedelta(hours=24)).strftime("%m-%d %H:%M")
        for key in list(self._conv.keys()):
            filtered = [m for m in self._conv[key] if m.get("time", "") >= cutoff]
            if filtered:
                self._conv[key] = filtered
            else:
                del self._conv[key]
        self._save()


# ══════════════════════════════════════════════════════════════════
#  消息处理器
# ══════════════════════════════════════════════════════════════════

class MessageHandler:
    def __init__(self, api: NapCatAPI, history: ChatHistory):
        self.api = api
        self.history = history
        self.auto_reply = config.get("auto_reply", {}).get("enabled", False)
        self._recent_ids: set = set()
        self._last_group_speak: dict[int, str] = {}
        self._last_reply_time: dict[int, float] = {}  # 每群上次回复时间戳
        self._name = config.get("style", {}).get("name", "我")
        self._reply_lock = asyncio.Lock()
        self._pending_task: asyncio.Task | None = None  # 正在等待的回复任务
        self._pending_data: dict | None = None  # 挂起的回复数据

    # ── 工具方法 ──────────────────────────────────────────────────

    def _save_config(self):
        try:
            with open(BASE_DIR / "config.json", "w", encoding="utf-8") as f:
                json.dump(config, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    async def _reply(self, msg_type, uid, gid, text):
        if msg_type == "private":
            await self.api.send_private_msg(uid, text)
        elif msg_type == "group":
            await self.api.send_group_msg(gid, text)

    def _needs_password(self) -> bool:
        return bool(config.get("password", ""))

    def _check_password(self, text: str) -> bool:
        pw = config.get("password", "")
        if not pw:
            return True
        parts = text.strip().split()
        return len(parts) >= 2 and parts[1] == pw

    @staticmethod
    def _extract_gid(text: str, fallback: int) -> int | None:
        for part in reversed(text.strip().split()):
            if part.isdigit():
                return int(part)
        return fallback if fallback else None

    # ── 群聊辅助 ──────────────────────────────────────────────────

    async def daily_bubble(self, force: bool = False):
        """定时在白名单群随机冒泡，force=True 时全发不分概率"""
        today = datetime.now().strftime("%Y-%m-%d")
        wl = config["auto_reply"].get("group_whitelist", [])
        gs = config.get("group_settings", {})
        for gid in wl:
            # 检查冒泡开关
            if gs.get(str(gid), {}).get("bubble") == "off" and not force:
                continue
            if not force and self._last_group_speak.get(gid, "") == today:
                continue
            hour = datetime.now().hour
            if not force and (hour < 8 or hour > 23):
                continue
            if not force and random.random() > 0.5:
                continue
            prompts = [
                "在群里随便说一句日常的话 10字以内",
                "吐槽一下今天 10字以内",
                "发一句群聊里常见的闲聊 10字以内",
                "说一句关于天气或吃饭的话 10字以内",
                "在群里随便接一句话 10字以内",
            ]
            prompt = random.choice(prompts)
            try:
                msg = ai_chat([{"role": "user", "content": prompt}], self._name)
                if msg:
                    await self.api.send_group_msg(gid, msg)
                    self._last_group_speak[gid] = today
                    logger.info(f"💬 群 {gid} 冒泡: {msg}")
            except Exception:
                pass

    async def _send_group_greeting(self, group_id: int):
        try:
            msg = ai_chat([{"role": "user", "content": "刚进一个群，发一句简短自然的招呼，10字以内"}], self._name)
            await self.api.send_group_msg(group_id, msg or "嗨")
            self._last_group_speak[group_id] = datetime.now().strftime("%Y-%m-%d")
        except Exception:
            pass

    # ── 主处理 ────────────────────────────────────────────────────

    async def handle_event(self, event: dict):
        post_type = event.get("post_type", "")
        if post_type != "message":
            return

        msg_type = event.get("message_type", "")
        user_id = event.get("user_id", 0)
        group_id = event.get("group_id", 0)
        raw_message = event.get("raw_message", "")
        message_id = event.get("message_id", 0)
        sender = event.get("sender", {})
        sender_name = sender.get("nickname", sender.get("card", str(user_id)))
        self_id = event.get("self_id", 0)

        if user_id == self_id or not raw_message:
            return

        # ── 语音消息 → 转文字再处理 ────────────────────────────
        if "[CQ:record" in raw_message:
            m = re.search(r'url=([^,\]]+)', raw_message)
            if m:
                voice_url = m.group(1)
                logger.info(f"收到语音消息 from {sender_name}")
                text = speech_to_text(voice_url)
                if text:
                    logger.info(f"语音识别: {text}")
                    raw_message = text
                else:
                    await self._reply(msg_type, user_id, group_id, "语音听不清 发文字吧")
                    return

        # ── 表情包/图片 → 用上下文生成回复 ──────────────────────
        if "[CQ:image" in raw_message or "[CQ:face" in raw_message:
            raw_message = "对方发了一张表情包 根据上下文简短回复 不超过10字"

        if message_id in self._recent_ids:
            return
        self._recent_ids.add(message_id)
        if len(self._recent_ids) > 200:
            self._recent_ids.clear()

        await self._on_message(msg_type, user_id, group_id, raw_message,
                               sender_name, str(self_id))

    async def _on_message(self, msg_type, user_id, group_id, text, sender_name, self_id):
        cmd = text.strip().lower()
        cmd_first = cmd.split()[0] if cmd else ""

        # ── 密码管理 ──────────────────────────────────────────────
        if cmd.startswith("设置密码 ") and not self._needs_password():
            parts = text.strip().split()
            if len(parts) >= 2:
                config["password"] = parts[1]
                self._save_config()
                await self._reply(msg_type, user_id, group_id, "🔐 密码已设置")
            return

        if cmd.startswith("修改密码 "):
            parts = text.strip().split()
            if len(parts) >= 3 and parts[1] == config.get("password", ""):
                config["password"] = parts[2]
                self._save_config()
                await self._reply(msg_type, user_id, group_id, "🔐 密码已修改")
            else:
                await self._reply(msg_type, user_id, group_id, "❌ 旧密码错误 或 格式: 修改密码 旧密码 新密码")
            return

        # ── 开关（需要密码）──────────────────────────────────────
        if cmd_first == "代聊开" and len(cmd.split()) <= 2:
            if not self._needs_password():
                await self._reply(msg_type, user_id, group_id, "🔐 请先设置密码: 设置密码 <密码>")
                return
            if not self._check_password(text):
                await self._reply(msg_type, user_id, group_id, "❌ 密码错误")
                return
            self.auto_reply = True
            config["auto_reply"]["enabled"] = True
            self._save_config()
            await self._reply(msg_type, user_id, group_id, "🤖 已开启")
            return

        if cmd_first == "代聊关" and len(cmd.split()) <= 2:
            if not self._needs_password():
                await self._reply(msg_type, user_id, group_id, "🔐 请先设置密码")
                return
            if not self._check_password(text):
                await self._reply(msg_type, user_id, group_id, "❌ 密码错误")
                return
            self.auto_reply = False
            config["auto_reply"]["enabled"] = False
            self._save_config()
            await self._reply(msg_type, user_id, group_id, "👤 已关闭")
            return

        # ── 状态查询 ──────────────────────────────────────────────
        if cmd == "代聊状态":
            wl = config["auto_reply"].get("group_whitelist", [])
            gs = config.get("group_settings", {})
            wl_info = []
            for gid in wl:
                s = gs.get(str(gid), {})
                m = s.get("mode", "all")
                cd = s.get("cooldown", 0)
                wl_info.append(f"{gid}({m}" + (f" {cd}s" if cd else "") + ")")
            await self._reply(msg_type, user_id, group_id,
                f"代聊: {'开' if self.auto_reply else '关'} | 群: {', '.join(wl_info) or '无'}")

        # ── 群白名单管理 ──────────────────────────────────────────
        if cmd_first in ("代聊群开", "代聊群加"):
            if not self._needs_password() or not self._check_password(text):
                await self._reply(msg_type, user_id, group_id, "❌ 需要密码")
                return
            gid = self._extract_gid(text, group_id)
            if not gid:
                await self._reply(msg_type, user_id, group_id, "用法: 代聊群开 <群号>")
                return
            wl = config["auto_reply"].setdefault("group_whitelist", [])
            if gid not in wl:
                wl.append(gid)
                self._save_config()
                await self._reply(msg_type, user_id, group_id, f"✅ 群 {gid} 已加入")
                if group_id == gid and random.random() < 0.5:
                    await self._send_group_greeting(gid)
            else:
                await self._reply(msg_type, user_id, group_id, f"群 {gid} 已在白名单")
            return

        if cmd_first in ("代聊群关", "代聊群删"):
            if not self._needs_password() or not self._check_password(text):
                await self._reply(msg_type, user_id, group_id, "❌ 需要密码")
                return
            gid = self._extract_gid(text, group_id)
            if not gid:
                await self._reply(msg_type, user_id, group_id, "用法: 代聊群关 <群号>")
                return
            wl = config["auto_reply"].get("group_whitelist", [])
            if gid in wl:
                wl.remove(gid)
                self._save_config()
                await self._reply(msg_type, user_id, group_id, f"👤 群 {gid} 已移出")
            return

        if cmd == "代聊群列表":
            wl = config["auto_reply"].get("group_whitelist", [])
            await self._reply(msg_type, user_id, group_id, f"📋 {wl or '无'}")
            return

        # ── 群冒泡开关 ──────────────────────────────────────────
        if cmd_first == "群冒泡开关":
            parts = text.strip().split()
            if len(parts) < 2:
                await self._reply(msg_type, user_id, group_id, "用法: 群冒泡开关 <群号>")
                return
            gid = parts[1]
            gs = config.setdefault("group_settings", {})
            cur = gs.setdefault(str(gid), {}).get("bubble", "on")
            gs[str(gid)]["bubble"] = "off" if cur == "on" else "on"
            self._save_config()
            s = gs[str(gid)].get("bubble", "on")
            await self._reply(msg_type, user_id, group_id, f"群 {gid} 冒泡: {s}")
            return

        # ── 一键群冒泡 ──────────────────────────────────────────
        if cmd_first == "群冒泡":
            if self._needs_password() and not self._check_password(text):
                await self._reply(msg_type, user_id, group_id, "需要密码")
                return
            await self.daily_bubble(force=True)
            await self._reply(msg_type, user_id, group_id, "已向白名单群发送随机消息")
            return

        # ── 群频率设置 ──────────────────────────────────────────
        if cmd_first == "群频率":
            parts = text.strip().split()
            gs = config.setdefault("group_settings", {})
            if len(parts) == 1:
                # 显示所有群频率
                lines = []
                for gid in config["auto_reply"].get("group_whitelist", []):
                    s = gs.get(str(gid), {})
                    mode = s.get("mode", "all")
                    cd = s.get("cooldown", 0)
                    lines.append(f"  {gid}: {mode}" + (f" {cd}s" if cd else ""))
                await self._reply(msg_type, user_id, group_id, "📊 群频率:\n" + "\n".join(lines or ["无"]))
                return
            if len(parts) >= 3:
                gid = parts[1]
                val = parts[2].lower()
                if val in ("all", "daily", "off"):
                    gs.setdefault(gid, {})["mode"] = val
                    self._save_config()
                    await self._reply(msg_type, user_id, group_id, f"✅ 群 {gid} 频率设为 {val}")
                elif val.endswith("s") and val[:-1].isdigit():
                    gs.setdefault(gid, {})["cooldown"] = int(val[:-1])
                    self._save_config()
                    await self._reply(msg_type, user_id, group_id, f"✅ 群 {gid} 冷却设为 {val}")
                else:
                    await self._reply(msg_type, user_id, group_id, "用法: 群频率 <群号> all|daily|off|30s")
            else:
                await self._reply(msg_type, user_id, group_id, "用法: 群频率 <群号> all|daily|off|30s")
            return

        # ── 记录对话 ────────────────────────────────────────────────
        conv_key = f"group_{group_id}" if msg_type == "group" else f"private_{user_id}"
        self.history.add(conv_key, "user", text, sender_name)

        # ── 自动回复 ────────────────────────────────────────────────
        if not self.auto_reply:
            return

        if msg_type == "private" and not config["auto_reply"].get("private_chat", True):
            return

        if msg_type == "group":
            wl = config["auto_reply"].get("group_whitelist", [])
            if group_id not in wl:
                return
            # 检查群频率设置
            gs = config.get("group_settings", {}).get(str(group_id), {})
            mode = gs.get("mode", "all")
            if mode == "off":
                return
            if mode == "daily":
                today = datetime.now().strftime("%Y-%m-%d")
                if self._last_group_speak.get(group_id, "") == today:
                    return
            cd = gs.get("cooldown", 0)
            if cd > 0:
                import time as _time
                now_ts = _time.time()
                last = self._last_reply_time.get(group_id, 0)
                if now_ts - last < cd:
                    return

        # ── 插队逻辑：如果正在等回复，先把旧回复快速发出 ────
        async with self._reply_lock:
            had_pending = self._pending_data is not None
            if had_pending:
                # 取消旧等待，快速发出旧回复
                if self._pending_task and not self._pending_task.done():
                    self._pending_task.cancel()
                old = self._pending_data
                self._pending_data = None
                # 异步发出旧回复（不等待）
                asyncio.create_task(self._send_reply(old, fast=True))
                # 40% 跳过新消息
                if random.random() > 0.6:
                    return
            # 记录当前消息为挂起
            data = (conv_key, msg_type, user_id, group_id, text, sender_name)
            self._pending_data = data
            task = asyncio.create_task(self._send_reply(data))
            self._pending_task = task

        await task

        async with self._reply_lock:
            if self._pending_data == data:
                self._pending_data = None

    async def _send_reply(self, data, fast=False):
        """发送回复：data=(conv_key, type, uid, gid, text, sender), fast=快速模式1-2秒"""
        conv_key, msg_type, user_id, group_id, text, sender_name = data
        delay = random.randint(1, 2) if fast else random.randint(5, 10)
        await asyncio.sleep(delay)

        msgs = self.history.get_for_ai(conv_key)
        msgs.append({"role": "user", "content": text})
        reply = ai_chat(msgs, self._name)

        if reply and reply.strip().upper() != "[SKIP]":
            self.history.add(conv_key, "assistant", reply, "我")
            if msg_type == "private":
                await self.api.send_private_msg(user_id, reply)
            elif msg_type == "group":
                await self.api.send_group_msg(group_id, reply)
                self._last_group_speak[group_id] = datetime.now().strftime("%Y-%m-%d")
                import time as _time
                self._last_reply_time[group_id] = _time.time()
            logger.info(f"🤖 → {sender_name}: {reply[:40]}")


# ══════════════════════════════════════════════════════════════════
#  WebSocket 桥接 — 连接 NapCatQQ
# ══════════════════════════════════════════════════════════════════

async def bubble_loop(handler: MessageHandler):
    """定时冒泡任务：默认每 20 分钟在白名单群随机发言一次
    修改频率：调整 asyncio.sleep() 的秒数 (1200 = 20分钟)
    """
    while True:
        await asyncio.sleep(1200)  # 20 分钟，可自行修改
        try:
            await handler.daily_bubble()
        except Exception as e:
            logger.error(f"冒泡异常: {e}")


async def main():
    ws_url = config["napcat"]["ws_url"]
    token = config["napcat"].get("access_token", "")
    api = NapCatAPI()
    history = ChatHistory()
    handler = MessageHandler(api, history)

    logger.info(f"QQ AI Chat 启动 | 模型: {MODEL_NAME} | WS: {ws_url}")

    # 启动后台冒泡任务 (如不需要可注释掉下面这行)
    asyncio.create_task(bubble_loop(handler))

    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    while True:
        try:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(ws_url, headers=headers) as ws:
                    logger.info("✅ 已连接 NapCatQQ")
                    async for msg in ws:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            try:
                                await handler.handle_event(json.loads(msg.data))
                            except json.JSONDecodeError:
                                pass
                        elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
        except Exception as e:
            logger.error(f"连接断开: {e}")
        logger.info("5秒后重连...")
        await asyncio.sleep(5)


if __name__ == "__main__":
    import os, sys, subprocess

    # 确保在项目目录
    os.chdir(Path(__file__).resolve().parent)

    # ── Windows: 杀掉旧的 bridge 进程防止多开 ──────────────────
    if sys.platform == "win32":
        result = subprocess.run(
            ['wmic', 'process', 'where', 'name="python.exe"', 'get', 'processid,commandline'],
            capture_output=True, text=True, shell=True
        )
        for line in result.stdout.split('\n'):
            if 'bridge.py' in line:
                pid = line.strip().split()[-1]
                if pid.isdigit():
                    subprocess.run(['taskkill', '/F', '/PID', pid],
                                   capture_output=True, shell=True)

    print("QQ AI Chat 启动中...")
    print(f"模型: {MODEL_NAME}")
    print("请确保 NapCatQQ 已启动并连接了你的 QQ 账号")
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("已退出")

#!/usr/bin/env python3
"""BazaCodex (web) — бэкенд для Render.

Переменные окружения:
  GROQ_API_KEY   обязателен — ключ Groq
  APP_PASSWORD   рекомендуется — пароль входа; без него любой посетитель тратит ваш ключ Groq
  PORT           Render задаёт сам

Render: Build Command  pip install -r requirements.txt
        Start Command  python main.py

Безопасность: у ИИ ТОЛЬКО файловые инструменты (list_dir, read_file, write_file,
update_file, delete_file). Команды ОС он не выполняет. У каждого посетителя своя
подпапка workspace/<session>/, выйти за её пределы нельзя.
Диск на бесплатном Render временный: файлы пропадают при перезапуске сервиса.
"""
import asyncio
import hmac
import json
import os
import re
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import httpx
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse

BASE = Path(__file__).parent.resolve()
WORKSPACE = (BASE / "workspace").resolve()
WORKSPACE.mkdir(parents=True, exist_ok=True)

PORT = int(os.environ.get("PORT", 8000))
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

MAX_STEPS = 12                  # раундов «модель -> инструменты» на один запрос
MAX_FILE_BYTES = 200_000        # размер одного файла
MAX_TOTAL_BYTES = 5_000_000     # квота на сессию
MAX_FILES = 200                 # файлов на сессию
MAX_PROMPT_CHARS = 20_000       # длина одного сообщения
MAX_HISTORY = 30                # сообщений истории, уходящих в модель
SESSION_TTL = 24 * 3600         # сессии старше суток удаляются

# Цены: $ за 1 млн токенов (вход/выход). Приблизительные — поправьте под свой тариф.
MODELS = {
    "llama-3.3-70b": {"id": "llama-3.3-70b-versatile", "ctx": 131072, "in": 0.59, "out": 0.79},
    "qwen-3-32b": {"id": "qwen/qwen3-32b", "ctx": 131072, "in": 0.29, "out": 0.59},
    "gpt-oss-120b": {"id": "openai/gpt-oss-120b", "ctx": 131072, "in": 0.15, "out": 0.75},
}
DEFAULT_MODEL = "llama-3.3-70b"

SYSTEM = (
    "Ты — BazaCodex, ИИ-агент для разработки. У тебя есть изолированная рабочая папка; "
    "все пути относительные (например src/main.py). Инструменты: list_dir, read_file, "
    "write_file, update_file, delete_file. Запускать команды ты не можешь — не обещай этого. "
    "Сначала посмотри папку (list_dir), перед правкой прочитай файл, мелкие изменения делай "
    "через update_file, новые файлы и полные переписывания — через write_file. "
    "Отвечай на языке пользователя, кратко; код в ответе — в блоках markdown с указанием языка."
)

TOOL_DEFS = {
    "list_dir": ("Показать содержимое папки (папки отмечены /).",
                 {"path": {"type": "string", "description": "Папка, по умолчанию корень"}}, []),
    "read_file": ("Прочитать текстовый файл.", {"path": {"type": "string"}}, ["path"]),
    "write_file": ("Создать или полностью перезаписать файл.",
                   {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
    "update_file": ("Заменить ровно одно вхождение old на new в существующем файле.",
                    {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
                    ["path", "old", "new"]),
    "delete_file": ("Удалить файл.", {"path": {"type": "string"}}, ["path"]),
}
TOOLS_SCHEMA = [
    {"type": "function", "function": {"name": n, "description": d,
                                      "parameters": {"type": "object", "properties": p, "required": r}}}
    for n, (d, p, r) in TOOL_DEFS.items()
]

SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


# --- рабочая папка сессии -----------------------------------------------------
class ToolError(Exception):
    """Ожидаемая ошибка инструмента — текст уходит модели."""


def session_root(sid: str) -> Path:
    root = WORKSPACE / sid
    root.mkdir(parents=True, exist_ok=True)
    os.utime(root, None)
    return root


def safe_path(root: Path, rel: str) -> Path:
    rel = (rel or "").strip().lstrip("/\\")
    full = (root / (rel or ".")).resolve()
    if full != root and root not in full.parents:
        raise ToolError("Путь выходит за пределы рабочей папки")
    return full


def rel_of(root: Path, p: Path) -> str:
    return p.relative_to(root).as_posix()


def scan(root: Path):
    out, total = [], 0
    for dp, dns, fns in os.walk(root):
        dns.sort()
        for f in sorted(fns):
            p = Path(dp) / f
            size = p.stat().st_size
            total += size
            out.append({"path": rel_of(root, p), "size": size})
    return out, total


def trim(text: str, limit: int = 12000) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n...[обрезано, всего {len(text)} символов]"


# --- инструменты --------------------------------------------------------------
def t_list_dir(root, path=""):
    d = safe_path(root, path)
    if not d.is_dir():
        raise ToolError(f"Папка не найдена: {path or '.'}")
    items = sorted(d.iterdir(), key=lambda p: (p.is_file(), p.name))
    lines = [p.name + ("/" if p.is_dir() else f"  ({p.stat().st_size} Б)") for p in items[:300]]
    return "\n".join(lines) or "(папка пуста)"


def t_read_file(root, path):
    p = safe_path(root, path)
    if not p.is_file():
        raise ToolError(f"Файл не найден: {path}")
    return trim(p.read_text(encoding="utf-8", errors="replace"))


def check_quota(root, path_obj, new_size):
    files, total = scan(root)
    exists = path_obj.is_file()
    old = path_obj.stat().st_size if exists else 0
    if new_size > MAX_FILE_BYTES:
        raise ToolError(f"Файл больше {MAX_FILE_BYTES // 1000} КБ")
    if not exists and len(files) >= MAX_FILES:
        raise ToolError(f"Достигнут лимит файлов ({MAX_FILES})")
    if total - old + new_size > MAX_TOTAL_BYTES:
        raise ToolError("Превышена квота рабочей папки")


def t_write_file(root, path, content):
    if not path or not path.strip():
        raise ToolError("Не указан путь")
    p = safe_path(root, path)
    if p == root or p.is_dir():
        raise ToolError("Указан путь к папке, а не к файлу")
    content = str(content)
    check_quota(root, p, len(content.encode("utf-8")))
    existed = p.exists()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return ("update" if existed else "create"), f"{'Обновлён' if existed else 'Создан'} {path} ({len(content)} символов)"


def t_update_file(root, path, old, new):
    p = safe_path(root, path)
    if not p.is_file():
        raise ToolError(f"Файл не найден: {path}")
    text = p.read_text(encoding="utf-8")
    n = text.count(old) if old else 0
    if n == 0:
        raise ToolError("Фрагмент old не найден в файле")
    if n > 1:
        raise ToolError(f"Фрагмент old встречается {n} раз — укажите более точный")
    updated = text.replace(old, str(new), 1)
    check_quota(root, p, len(updated.encode("utf-8")))
    p.write_text(updated, encoding="utf-8")
    return "update", f"Файл {path} обновлён"


def t_delete_file(root, path):
    p = safe_path(root, path)
    if not p.is_file():
        raise ToolError(f"Файл не найден: {path}")
    p.unlink()
    return "delete", f"Удалён {path}"


def run_tool(root, name, args):
    """Возвращает (action|None, текст результата). Бросает ToolError при ошибке."""
    if name == "list_dir":
        return None, t_list_dir(root, **args)
    if name == "read_file":
        return "read", t_read_file(root, **args)
    if name == "write_file":
        return t_write_file(root, **args)
    if name == "update_file":
        return t_update_file(root, **args)
    if name == "delete_file":
        return t_delete_file(root, **args)
    raise ToolError(f"Неизвестный инструмент: {name}")


def log_start(name, a):
    p = a.get("path") or ""
    return {
        "list_dir": f"Просмотр папки {p or '/'}...",
        "read_file": f"Чтение файла {p}...",
        "write_file": f"Запись файла {p}...",
        "update_file": f"Обновление файла {p}...",
        "delete_file": f"Удаление файла {p}...",
    }.get(name, f"Инструмент {name}...")


# --- Groq ---------------------------------------------------------------------
async def stream_completion(client, payload, send):
    key = os.environ.get("GROQ_API_KEY", "")
    content, calls, usage = "", {}, None
    async with client.stream("POST", GROQ_URL, json=payload, headers={"Authorization": f"Bearer {key}"}) as r:
        if r.status_code != 200:
            body = (await r.aread()).decode(errors="replace")
            try:
                msg = json.loads(body)["error"]["message"]
            except Exception:  # noqa: BLE001
                msg = body[:300]
            raise RuntimeError(f"Groq {r.status_code}: {msg}")
        async for line in r.aiter_lines():
            if not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if raw == "[DONE]":
                break
            try:
                chunk = json.loads(raw)
            except ValueError:
                continue
            usage = chunk.get("usage") or (chunk.get("x_groq") or {}).get("usage") or usage
            for ch in chunk.get("choices", []):
                d = ch.get("delta") or {}
                if d.get("content"):
                    content += d["content"]
                    await send({"type": "token", "content": d["content"]})
                for tc in d.get("tool_calls") or []:
                    slot = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                    fn = tc.get("function") or {}
                    slot["id"] = tc.get("id") or slot["id"]
                    slot["name"] = slot["name"] or fn.get("name", "")
                    slot["args"] += fn.get("arguments") or ""
    return content, [calls[k] for k in sorted(calls)], usage


async def run_agent(data, root, send):
    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError("На сервере не задан GROQ_API_KEY")

    key = data.get("model") if data.get("model") in MODELS else DEFAULT_MODEL
    model = MODELS[key]

    msgs = [{"role": "system", "content": SYSTEM}]
    history = [m for m in (data.get("messages") or []) if isinstance(m, dict)][-MAX_HISTORY:]
    for m in history:
        if m.get("role") in ("user", "assistant") and m.get("content"):
            msgs.append({"role": m["role"], "content": str(m["content"])[:MAX_PROMPT_CHARS]})
    if len(msgs) == 1 or msgs[-1]["role"] != "user":
        raise RuntimeError("Пустой запрос")

    sent_pt = sent_ct = 0
    async with httpx.AsyncClient(timeout=httpx.Timeout(180, connect=15)) as client:
        for step in range(1, MAX_STEPS + 1):
            await send({"type": "log", "level": "RUN", "text": f"Запрос к модели {key} (шаг {step})..."})
            payload = {
                "model": model["id"], "messages": msgs, "stream": True,
                "stream_options": {"include_usage": True}, "temperature": 0.3,
                "tools": TOOLS_SCHEMA, "tool_choice": "auto",
            }
            if key == "qwen-3-32b":
                payload["reasoning_format"] = "hidden"   # скрыть <think>

            content, calls, usage = await stream_completion(client, payload, send)

            if usage:
                pt, ct = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
                sent_pt += pt
                sent_ct += ct
                await send({
                    "type": "usage", "promptTokens": pt, "completionTokens": ct,
                    "contextPct": min(100.0, (pt + ct) / model["ctx"] * 100),
                    "costUsd": (pt * model["in"] + ct * model["out"]) / 1_000_000,
                })

            if not calls:
                await send({"type": "log", "level": "OK", "text": f"Готово. Токенов за запрос: {sent_pt + sent_ct}."})
                await send({"type": "done"})
                return

            for c in calls:
                c["id"] = c["id"] or f"call_{uuid.uuid4().hex[:8]}"
            msgs.append({
                "role": "assistant", "content": content or None,
                "tool_calls": [{"id": c["id"], "type": "function",
                                "function": {"name": c["name"], "arguments": c["args"] or "{}"}} for c in calls],
            })

            for c in calls:
                try:
                    args = json.loads(c["args"] or "{}")
                    if not isinstance(args, dict):
                        raise ValueError
                except ValueError:
                    args = {}
                await send({"type": "tool_call", "id": c["id"], "tool": c["name"], "args": args})
                await send({"type": "log", "level": "INFO", "text": log_start(c["name"], args)})

                ok, action, result = True, None, ""
                try:
                    action, result = await asyncio.to_thread(run_tool, root, c["name"], args)
                except ToolError as e:
                    ok, result = False, f"Ошибка: {e}"
                except TypeError as e:
                    ok, result = False, f"Ошибка: неверные аргументы ({e})"
                except Exception as e:  # noqa: BLE001
                    ok, result = False, f"Ошибка: {e}"

                path = args.get("path") if isinstance(args.get("path"), str) else ""
                await send({"type": "tool_result", "id": c["id"], "ok": ok, "result": result[:400],
                            "path": path, "action": action})
                if ok:
                    ok_text = {"create": f"Файл создан: {path}", "update": f"Файл обновлён: {path}",
                               "delete": f"Файл удалён: {path}"}.get(action, "Выполнено.")
                    await send({"type": "log", "level": "OK", "text": ok_text})
                    if action in ("create", "update", "delete"):
                        files, _ = await asyncio.to_thread(scan, root)
                        await send({"type": "files", "files": files})
                else:
                    await send({"type": "log", "level": "ERR", "text": result})
                msgs.append({"role": "tool", "tool_call_id": c["id"], "content": result})

        await send({"type": "token", "content": "\n\n_Достигнут лимит шагов агента. Напишите «продолжай»._"})
        await send({"type": "done"})


# --- уборка старых сессий -------------------------------------------------------
def cleanup_sessions():
    now = time.time()
    for d in WORKSPACE.iterdir():
        try:
            if d.is_dir() and now - d.stat().st_mtime > SESSION_TTL:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


async def cleanup_loop():
    while True:
        await asyncio.to_thread(cleanup_sessions)
        await asyncio.sleep(3600)


@asynccontextmanager
async def lifespan(_app):
    task = asyncio.create_task(cleanup_loop())
    yield
    task.cancel()


# --- HTTP / WebSocket -----------------------------------------------------------
app = FastAPI(title="BazaCodex", lifespan=lifespan)


@app.get("/")
async def index():
    return FileResponse(BASE / "index.html")


@app.get("/health")
async def health():
    return PlainTextResponse("ok")


@app.get("/api/info")
async def info():
    return {
        "models": [{"key": k, "id": v["id"], "ctx": v["ctx"], "in": v["in"], "out": v["out"]} for k, v in MODELS.items()],
        "default": DEFAULT_MODEL,
        "hasKey": bool(os.environ.get("GROQ_API_KEY")),
        "needsPassword": bool(os.environ.get("APP_PASSWORD")),
        "limits": {"fileBytes": MAX_FILE_BYTES, "totalBytes": MAX_TOTAL_BYTES, "files": MAX_FILES},
    }


def authorized(data) -> bool:
    pw = os.environ.get("APP_PASSWORD")
    if not pw:
        return True
    return hmac.compare_digest(str(data.get("password", "")).encode(), pw.encode())


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    # только тот же origin, что и у сайта (защита от чужих страниц)
    origin = ws.headers.get("origin")
    if origin and urlparse(origin).netloc != ws.headers.get("host"):
        await ws.close(code=1008)
        return
    await ws.accept()

    async def send(obj):
        await ws.send_text(json.dumps(obj, ensure_ascii=False))

    async def guarded(data, root):
        try:
            await run_agent(data, root, send)
        except asyncio.CancelledError:
            try:
                await send({"type": "log", "level": "ERR", "text": "Остановлено пользователем."})
                await send({"type": "done", "stopped": True})
            except Exception:  # noqa: BLE001
                pass
        except Exception as e:  # noqa: BLE001
            try:
                await send({"type": "log", "level": "ERR", "text": str(e)})
                await send({"type": "error", "message": str(e)})
            except Exception:  # noqa: BLE001
                pass

    task = None
    try:
        while True:
            try:
                data = json.loads(await ws.receive_text())
                if not isinstance(data, dict):
                    continue
            except ValueError:
                continue

            kind = data.get("type")
            if kind == "stop":
                if task and not task.done():
                    task.cancel()
                continue

            if not authorized(data):
                await send({"type": "error", "code": "auth", "message": "Неверный пароль"})
                continue
            sid = str(data.get("session", ""))
            if not SESSION_RE.match(sid):
                await send({"type": "error", "message": "Некорректный идентификатор сессии"})
                continue
            root = session_root(sid)

            if kind == "hello":
                files, _ = await asyncio.to_thread(scan, root)
                await send({"type": "files", "files": files})
                await send({"type": "ready"})
            elif kind == "read":
                try:
                    p = safe_path(root, str(data.get("path", "")))
                    if not p.is_file():
                        raise ToolError("Файл не найден")
                    text = p.read_text(encoding="utf-8", errors="replace")
                    await send({"type": "file", "path": rel_of(root, p), "content": text})
                except ToolError as e:
                    await send({"type": "file", "path": str(data.get("path", "")), "error": str(e)})
            elif kind == "prompt":
                if task and not task.done():
                    await send({"type": "error", "message": "Предыдущий запрос ещё выполняется"})
                    continue
                task = asyncio.create_task(guarded(data, root))
    except WebSocketDisconnect:
        pass
    finally:
        if task and not task.done():
            task.cancel()


if __name__ == "__main__":
    if not os.environ.get("GROQ_API_KEY"):
        print("⚠️  GROQ_API_KEY не задан")
    if not os.environ.get("APP_PASSWORD"):
        print("⚠️  APP_PASSWORD не задан — сайт открыт для всех, ключ Groq будет тратиться на любых посетителей")
    uvicorn.run(app, host="0.0.0.0", port=PORT)

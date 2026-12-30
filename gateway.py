#!/usr/bin/env python3
"""自建免费引擎聚合网关（OpenAI 兼容，本机专用）。

替代第三方 FreeLLMAPI：不装外部代码、不集中存 key、不监听外网。
复用 router.py：key 只从环境变量读取，按岗位公平轮换（近7天成功件数升序）、429/报错自动切下一免费引擎、
usage.jsonl 记账（不记提示词原文）。

安全边界：
- 只绑 127.0.0.1，--host 传其他值直接拒绝启动。
- 默认只用免费引擎：paid_no_free_tier 引擎（如 DeepSeek）一律排除；
  付费专岗（chinese_final 等）须启动时显式 --allow-paid 才放行。
- 可选本机令牌：环境变量 CNP_GATEWAY_TOKEN 设置后，请求须带
  Authorization: Bearer <token>；令牌不写文件、不进日志。
- 请求体上限 256KB；串行执行防免费额度并发打爆（GLM 免费档 1 并发）。

用法：
  python3 gateway.py                 # 127.0.0.1:8765
  python3 gateway.py --port 9000
  curl http://127.0.0.1:8765/health
  curl http://127.0.0.1:8765/v1/models
  curl http://127.0.0.1:8765/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"free/copywriting","messages":[{"role":"user","content":"写一句广告语"}]}'

model 写法：free/<岗位>（copywriting/translation/review/code/hotspot/
batch/second_opinion/fallback/complex_code/complex_task），或直接写岗位名；
也可 model=free-auto + 请求头 X-CNP-Role: <岗位>。stream=true 返回 SSE 单块。
"""
import argparse
import hmac
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import router  # noqa: E402

MAX_BODY = 256 * 1024
EXEC_LOCK = threading.Lock()
ALLOW_PAID = False


def free_engines(config, role):
    """岗位引擎过滤：启用 +（默认）免费。返回 (可用列表, 被排除的付费列表)。"""
    engines = router.pick_engines(config, role)
    if ALLOW_PAID:
        return engines, []
    free = [e for e in engines
            if not config["providers"][e].get("paid_no_free_tier")]
    paid = [e for e in engines if e not in free]
    return free, paid


def resolve_role(config, model, header_role):
    roles = config.get("roles", {})
    candidate = (header_role or "").strip()
    if not candidate and model:
        m = str(model).strip()
        candidate = m.split("/", 1)[1] if m.startswith("free/") else m
        if candidate in ("free-auto", "auto", ""):
            candidate = "fallback"
    if candidate not in roles:
        raise ValueError(f"未知岗位 {candidate!r}，可选：{sorted(roles)}")
    return candidate


def messages_to_prompt(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages 必须是非空数组")
    parts = []
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("messages 每项必须是对象")
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        if isinstance(content, list):  # OpenAI 多模态段：只取文本段
            content = "".join(str(p.get("text", "")) for p in content
                              if isinstance(p, dict) and p.get("type") == "text")
        content = str(content).strip()
        if content:
            parts.append(content if role == "user" and len(messages) == 1
                         else f"[{role}]\n{content}")
    if not parts:
        raise ValueError("messages 无文本内容")
    return "\n\n".join(parts)


def chat_completion(config, payload, header_role=None):
    role = resolve_role(config, payload.get("model"), header_role)
    prompt = messages_to_prompt(payload.get("messages"))
    engines, paid_excluded = free_engines(config, role)
    if not engines:
        raise PermissionError(
            f"岗位 {role} 只有付费引擎 {paid_excluded}，免费网关默认不调用；"
            "确需付费请以 --allow-paid 启动（显式开启）")
    max_tokens = payload.get("max_tokens")
    with EXEC_LOCK:  # 串行：护免费额度并发与公平计数一致性
        result = router.run_role(config, role, prompt, engines=engines,
                                 max_tokens=max_tokens, step="gateway")
    if not result["ok"]:
        raise RuntimeError(result["text"])
    usage = router.normalize_tokens(result.get("usage")) or {}
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex[:24],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": f"free/{role}",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": result["text"]},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens") or 0,
            "completion_tokens": usage.get("completion_tokens") or 0,
            "total_tokens": usage.get("total_tokens") or 0,
        },
        "x_cnp": {
            "provider": result["provider"],
            "provider_model": result["model"],
            "latency_ms": result["latency_ms"],
            "attempts": [{"provider": a["provider"], "status": a["status"]}
                         for a in result["attempts"]],
            "paid_excluded": paid_excluded,
        },
    }


def models_list(config):
    data = []
    for role in sorted(config.get("roles", {})):
        engines, paid = free_engines(config, role)
        data.append({
            "id": f"free/{role}", "object": "model", "owned_by": "cnp-gateway",
            "x_cnp_engines": engines, "x_cnp_paid_excluded": paid,
        })
    return {"object": "list", "data": data}


class Handler(BaseHTTPRequestHandler):
    server_version = "CNPGateway/1.0"

    def log_message(self, fmt, *args):  # 不记路径外信息，更不记提示词
        sys.stderr.write("%s %s\n" % (self.command, self.path.split("?")[0]))

    def _send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, code, message, err_type="invalid_request_error"):
        self._send_json(code, {"error": {"message": message, "type": err_type,
                                         "code": code}})

    def _authorized(self):
        token = os.environ.get("CNP_GATEWAY_TOKEN", "")
        if not token:
            return True
        given = self.headers.get("Authorization", "")
        return hmac.compare_digest(given, f"Bearer {token}")

    def do_GET(self):
        if not self._authorized():
            return self._error(401, "unauthorized", "auth_error")
        config, _ = router.load_config()
        if self.path == "/health":
            free = [n for n, c in config["providers"].items()
                    if router.is_enabled(c) and os.environ.get(c.get("api_key_env",""))
                    and not c.get("paid_no_free_tier")]
            return self._send_json(200, {
                "ok": True, "bind": "127.0.0.1", "allow_paid": ALLOW_PAID,
                "free_engines_connected": free,
                "roles": sorted(config.get("roles", {})),
            })
        if self.path == "/v1/models":
            return self._send_json(200, models_list(config))
        return self._error(404, "not found")

    def do_POST(self):
        if not self._authorized():
            return self._error(401, "unauthorized", "auth_error")
        if self.path != "/v1/chat/completions":
            return self._error(404, "not found")
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY:
            return self._error(413, f"请求体须在 1..{MAX_BODY} 字节")
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return self._error(400, "JSON 解析失败")
        config, _ = router.load_config()
        try:
            result = chat_completion(config, payload,
                                     self.headers.get("X-CNP-Role"))
        except PermissionError as e:
            return self._error(403, str(e), "paid_engine_blocked")
        except ValueError as e:
            return self._error(400, str(e))
        except RuntimeError as e:
            return self._error(502, str(e), "all_engines_unavailable")
        if payload.get("stream"):
            return self._send_sse(result)
        return self._send_json(200, result)

    def _send_sse(self, result):
        chunk = {
            "id": result["id"], "object": "chat.completion.chunk",
            "created": result["created"], "model": result["model"],
            "choices": [{"index": 0, "delta": {
                "role": "assistant",
                "content": result["choices"][0]["message"]["content"]},
                "finish_reason": "stop"}],
            "x_cnp": result["x_cnp"],
        }
        body = (f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                "data: [DONE]\n\n").encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    global ALLOW_PAID
    ap = argparse.ArgumentParser(description="自建免费引擎聚合网关（本机专用）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--allow-paid", action="store_true",
                    help="放行付费引擎（默认关；显式开启）")
    args = ap.parse_args()
    if args.host != "127.0.0.1":
        print("拒绝启动：网关只绑 127.0.0.1，不监听外网", file=sys.stderr)
        return 2
    ALLOW_PAID = args.allow_paid
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"CNP 免费聚合网关 http://127.0.0.1:{args.port} "
          f"allow_paid={ALLOW_PAID} token={'on' if os.environ.get('CNP_GATEWAY_TOKEN') else 'off'}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())

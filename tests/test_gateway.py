#!/usr/bin/env python3
"""gateway 自测：不发真实请求（monkeypatch run_role），不花额度。"""
import json
import os
import sys
import threading
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gateway  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import router  # noqa: E402


def main():
    config, _ = router.load_config()
    assert gateway.resolve_role(config, "free/copywriting", None) == "copywriting"
    assert gateway.resolve_role(config, "free-auto", "review") == "review"
    assert gateway.messages_to_prompt(
        [{"role": "user", "content": "你好"}]) == "你好"
    # 免费过滤：任何岗位默认不含付费引擎
    for role in config["roles"]:
        engines, paid = gateway.free_engines(config, role)
        assert all(not config["providers"][e].get("paid_no_free_tier")
                   for e in engines), role
    # 付费专岗默认拒绝
    try:
        gateway.chat_completion(config, {
            "model": "free/chinese_final",
            "messages": [{"role": "user", "content": "润色"}]})
        raise AssertionError("chinese_final 应被免费网关拒绝")
    except PermissionError:
        pass
    # 假 run_role 验证 OpenAI 响应形状
    orig = router.run_role
    router.run_role = lambda *a, **k: {
        "ok": True, "provider": "glm", "text": "测试回复", "model": "glm-4.7-flash",
        "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        "latency_ms": 12, "attempts": [{"provider": "glm", "status": "ok"}]}
    try:
        out = gateway.chat_completion(config, {
            "model": "free/copywriting",
            "messages": [{"role": "user", "content": "写一句"}]})
    finally:
        router.run_role = orig
    assert out["choices"][0]["message"]["content"] == "测试回复"
    assert out["usage"]["total_tokens"] == 7 and out["x_cnp"]["provider"] == "glm"
    # HTTP 层：health/models + 非本机绑定拒绝逻辑（只测 health）
    server = gateway.ThreadingHTTPServer(("127.0.0.1", 0), gateway.Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            health = json.loads(r.read())
        assert health["ok"] and health["bind"] == "127.0.0.1"
        assert "deepseek" not in health["free_engines_connected"]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
            models = json.loads(r.read())
        assert any(m["id"] == "free/copywriting" for m in models["data"])
    finally:
        server.shutdown()
    print("test_gateway OK")


if __name__ == "__main__":
    main()

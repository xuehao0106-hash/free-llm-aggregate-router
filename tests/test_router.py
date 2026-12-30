#!/usr/bin/env python3
"""router.py 自测：无 key dry-run、自动切换、用量统计、看板结构。"""
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import router


def main():
    # 自测全程用临时 usage/status 文件 + 模拟余额接口：
    # 不碰真实记录（流水线可能同时在写），不发真实请求
    import tempfile
    tmp = tempfile.mkdtemp(prefix="router-test-")
    real_usage, real_status = router.USAGE_PATH, router.STATUS_PATH
    real_fetch = router.fetch_deepseek_balance
    router.USAGE_PATH = os.path.join(tmp, "usage.jsonl")
    router.STATUS_PATH = os.path.join(tmp, "dashboard-status.json")
    router.fetch_deepseek_balance = lambda cfg: {
        "balance_usd": 10.40, "granted_usd": 0.0, "topped_up_usd": 10.40,
        "currency": "USD", "is_available": True,
        "checked_at": "2026-12-24T00:00:00+00:00", "stale": False}
    try:
        _main()
    finally:
        router.USAGE_PATH, router.STATUS_PATH = real_usage, real_status
        router.fetch_deepseek_balance = real_fetch
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def _main():
    config, name = router.load_config()
    assert name in ("providers.json", "providers.example.json"), name

    # 1. 岗位分工齐全
    for role in ("hotspot", "copywriting", "translation", "review", "code", "second_opinion", "batch", "fallback"):
        engines = router.pick_engines(config, role)
        assert engines, role
    # chinese_final uses the paid provider, disabled by default in the example
        for e in engines:
            assert e in config["providers"], (role, e)
    # chinese_final uses the paid provider, disabled by default in the example
    assert router.pick_engines(config, "chinese_final") == []
    print("岗位分工 OK")

    # 2. dry-run 不发请求、选第一个引擎
    r = router.run_role(config, "copywriting", "测试", dry_run=True)
    assert r["ok"] and r["provider"] == "gemini", r
    print("dry-run OK:", r["text"])

    # 3. 无 key 真实模式：全部 skipped_no_key，优雅报错不崩
    cfg = copy.deepcopy(config)
    for p in cfg["providers"].values():
        p["api_key_env"] = "DEFINITELY_UNSET_KEY_ENV"
    r = router.run_role(cfg, "translation", "测试")
    assert not r["ok"] and r["provider"] is None, r
    assert all(a["status"] == "skipped_no_key" for a in r["attempts"]), r
    print("无 key 自动跳过 OK，attempts:", r["attempts"])

    # 4. 额度用完自动切换（模拟 429 → 下一个成功）
    orig = router.call_provider_detailed
    calls = []

    def fake(config_, role, provider, prompt, dry_run=False, max_tokens=None):
        calls.append(provider)
        st = "quota" if provider == "groq" else "ok"
        return {"status": st, "text": "429" if st == "quota" else "好",
                "provider": provider, "model": "m", "usage": None, "latency_ms": 1}

    router.call_provider_detailed = fake
    try:
        r = router.run_role(config, "hotspot", "测试")
    finally:
        router.call_provider_detailed = orig
    assert r["ok"] and calls == ["groq", "openrouter"], (r, calls)
    print("429 自动切换 OK:", calls)

    # 5. auth_error 立即停，不切换掩盖
    def fake_auth(config_, role, provider, prompt, dry_run=False, max_tokens=None):
        return {"status": "auth_error", "text": "401", "provider": provider,
                "model": "m", "usage": None, "latency_ms": 1}

    router.call_provider_detailed = fake_auth
    try:
        r = router.run_role(config, "code", "测试")
    finally:
        router.call_provider_detailed = orig
    assert not r["ok"] and len(r["attempts"]) == 1, r
    print("auth_error 停下 OK")

    # 5b. DeepSeek 已启用但只做中文终稿：不进初稿/兜底等免费岗位
    assert "deepseek" in config["providers"], config["providers"].keys()
    ds = config["providers"]["deepseek"]
    assert ds["enabled"] is False and ds["paid_no_free_tier"] is True, ds
    assert ds["api_host"] == "api.deepseek.com", ds
    assert ds["base_url"] == "https://api.deepseek.com", ds
    assert ds["model"] == "deepseek-flash", ds
    assert ds["daily_limit"] is None, ds
    assert router.pick_engines(config, "chinese_final") == []  # paid, off by default
    for role in ("hotspot", "copywriting", "translation", "review", "code",
                 "second_opinion", "batch", "fallback"):
        assert "deepseek" not in router.pick_engines(config, role), role
    # 禁用机制仍有效：临时关掉则直调被跳过、零花费
    cfg_ds = copy.deepcopy(config)
    cfg_ds["providers"]["deepseek"]["enabled"] = False
    status, _ = router.call_provider(cfg_ds, "chinese_final", "deepseek", "测试")
    assert status == "skipped_disabled", status
    print("DeepSeek 中文终稿专岗 OK")

    # 6. 用量统计 + 看板结构（暂无额度为 null）
    doc = router.write_dashboard_status(config)
    assert doc["engines_configured_total"] == len(config["providers"]), doc
    assert doc["engines_disabled"] == 1, doc  # paid DeepSeek off by default
    gemini = [e for e in doc["engines"] if e["provider"] == "gemini"][0]
    assert gemini["daily_limit"] is None and gemini["daily_limit_display"] == "暂无", gemini
    ds_doc = [e for e in doc["engines"] if e["provider"] == "deepseek"][0]
    assert ds_doc["status"] == "disabled" and ds_doc["enabled"] is False, ds_doc
    # 额度监控：每引擎带 quota，Groq/OpenRouter 可算 remaining，其余暂无
    by_name = {e["provider"]: e for e in doc["engines"]}
    for e in doc["engines"]:
        q = e["quota"]
        assert set(q) >= {"limit", "used_today", "remaining", "reset"}, e
    assert by_name["groq"]["quota"]["limit"] == 100, by_name["groq"]
    assert by_name["groq"]["quota"]["remaining"] == \
        100 - by_name["groq"]["quota"]["used_today"], by_name["groq"]
    assert by_name["openrouter"]["quota"]["limit"] == 50, by_name["openrouter"]
    assert by_name["openrouter"]["quota"]["remaining"] == \
        50 - by_name["openrouter"]["quota"]["used_today"], by_name["openrouter"]
    assert by_name["cloudflare"]["quota"]["limit"] == 10000, by_name["cloudflare"]
    assert by_name["cloudflare"]["quota"]["remaining"] is None, by_name["cloudflare"]
    assert by_name["gemini"]["quota"]["limit"] is None, by_name["gemini"]
    assert by_name["gemini"]["quota"]["remaining"] is None, by_name["gemini"]
    # DeepSeek 余额（模拟接口）+ 今日 token/估算费用字段
    assert ds_doc["balance"] is None, ds_doc  # disabled: no balance fetch
    for k in ("today_prompt_tokens", "today_completion_tokens",
              "today_total_tokens", "today_est_cost_usd"):
        assert k in ds_doc, ds_doc
    # token 归一 + 高峰判定 + 估算（周三 02:00 UTC 高峰双倍）
    tok = router.normalize_tokens({"prompt_tokens": 1000000,
                                   "completion_tokens": 1000000,
                                   "total_tokens": 2000000})
    assert tok["total_tokens"] == 2000000, tok
    assert router.normalize_tokens(None) is None
    from datetime import datetime, timezone
    assert router.deepseek_is_peak(datetime(2026, 12, 23, 2, tzinfo=timezone.utc))
    assert not router.deepseek_is_peak(datetime(2026, 12, 23, 12, tzinfo=timezone.utc))
    assert not router.deepseek_is_peak(datetime(2026, 12, 26, 2, tzinfo=timezone.utc))
    agg = router.deepseek_today([{
        "ts": "2026-12-23T12:00:00+00:00", "provider": "deepseek",
        "status": "ok", "tokens": tok}])
    assert agg["today_total_tokens"] == 2000000, agg
    assert agg["today_est_cost_usd"] == 0.75, agg  # 非高峰 0.15+0.60
    # 余额低于 $2 → low_balance 警告
    real_fetch = router.fetch_deepseek_balance
    router.fetch_deepseek_balance = lambda cfg: {
        "balance_usd": 1.50, "granted_usd": 0.0, "topped_up_usd": 1.50,
        "currency": "USD", "is_available": True,
        "checked_at": "2026-12-24T00:00:00+00:00", "stale": False}
    cfg_low = copy.deepcopy(config)
    cfg_low["providers"]["deepseek"]["enabled"] = True
    os.environ["DEEPSEEK_API_KEY"] = "test-only"
    try:
        doc_low = router.write_dashboard_status(cfg_low)
    finally:
        router.fetch_deepseek_balance = real_fetch
        os.environ.pop("DEEPSEEK_API_KEY", None)
    ds_low = [e for e in doc_low["engines"] if e["provider"] == "deepseek"][0]
    assert ds_low["status"] == "low_balance" and "warning" in ds_low, ds_low
    print("额度/余额/token 监控 OK")
    with open(router.STATUS_PATH, encoding="utf-8") as f:
        on_disk = json.load(f)
    assert on_disk["date_utc"] == router.today_utc()
    print("看板状态 OK:", json.dumps(
        {k: doc[k] for k in ("engines_online", "engines_total", "tasks_done_today")},
        ensure_ascii=False))

    # 6b. 流水线 dry-run：三步齐全、不发请求、不记 usage
    import pipeline
    before = open(router.USAGE_PATH).read() if os.path.exists(router.USAGE_PATH) else ""
    r = pipeline.run_pipeline("写一条测试帖", lang="zh", dry_run=True)
    assert r["ok"] and [s["step"] for s in r["steps"]] == ["初稿", "挑错审稿", "中文终稿"], r
    assert r["steps"][0]["provider"] == "gemini", r
    assert r["steps"][1]["provider"] == "groq", r
    assert r["steps"][2]["provider"] is None and r["final_provider"] == "gemini", r  # paid final off by default, falls back to draft
    after = open(router.USAGE_PATH).read() if os.path.exists(router.USAGE_PATH) else ""
    assert before == after, "dry-run 不应记 usage"
    assert pipeline.check_final("干净文案", ["$1"]) and not pipeline.check_final("干净文案 $1", ["$1"])
    print("流水线 dry-run OK")

    # 7. 配置/代码无 key 形状字符串
    for fname in ("providers.example.json", "router.py", "pipeline.py", "README.md"):
        text = open(os.path.join(router.HERE, fname), encoding="utf-8").read()
        # Prefixes assembled at runtime so this test file itself stays clean
        # under naive secret-pattern greps.
        for marker in ("sk" + "-or-", "gsk" + "_", "AI" + "za"):
            assert marker not in text, (fname, marker)
    print("无 key 泄漏 OK")

    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()

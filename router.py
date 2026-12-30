#!/usr/bin/env python3
"""免费多 AI 引擎调度层（第一版）。

按岗位选引擎、额度用完自动切换、记录用量、汇总状态。
API key 只从环境变量读取（见 providers.example.json 的 api_key_env），
不写进代码、配置或日志。本模块不记录提示词原文。

用法：
  python3 router.py --dry-run --role copywriting --prompt "写一句广告语"
  python3 router.py --role translation --prompt "..."     # 真实调用，需已连接
  python3 router.py --status                               # 只刷新看板状态
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
USAGE_PATH = os.path.join(HERE, "usage.jsonl")
STATUS_PATH = os.path.join(HERE, "dashboard-status.json")



def load_config():
    for name in ("providers.json", "providers.example.json"):
        path = os.path.join(HERE, name)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f), name
    raise FileNotFoundError("providers.json / providers.example.json 都不存在")


def today_utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def log_usage(record):
    record = {"ts": datetime.now(timezone.utc).isoformat(), **record}
    with open(USAGE_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def read_usage_records_today():
    records = []
    if not os.path.exists(USAGE_PATH):
        return records
    prefix = today_utc()
    with open(USAGE_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("ts", "").startswith(prefix):
                records.append(rec)
    return records


def read_usage_today():
    counts = {}
    for rec in read_usage_records_today():
        if rec.get("status") == "ok":
            counts[rec["provider"]] = counts.get(rec["provider"], 0) + 1
    return counts


# 已真正发出的请求状态（额度监控口径；skipped_* 没发请求不计数）
SENT_STATUSES = ("ok", "error", "quota", "auth_error")


def normalize_tokens(usage):
    """把响应 usage 归一成 prompt/completion/total tokens；没有返回 None。"""
    if not isinstance(usage, dict):
        return None
    def num(*keys):
        for k in keys:
            v = usage.get(k)
            if isinstance(v, (int, float)):
                return int(v)
        return None
    prompt = num("prompt_tokens", "input_tokens")
    completion = num("completion_tokens", "output_tokens")
    total = num("total_tokens")
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    if prompt is None and completion is None and total is None:
        return None
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": total}


def is_enabled(provider_cfg):
    """enabled 缺省为 True；显式 false（如 DeepSeek 付费引擎待批准）= 禁用。"""
    return provider_cfg.get("enabled", True) is not False


def usage_counts_7d():
    """近7天成功调用数，供八引擎公平轮换；只读 usage，不记提示词。"""
    from datetime import timedelta
    cutoff = datetime.now(timezone.utc) - timedelta(days=7)
    counts = {}
    if not os.path.exists(USAGE_PATH):
        return counts
    with open(USAGE_PATH, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                ts = datetime.fromisoformat(rec.get("ts", ""))
            except (json.JSONDecodeError, ValueError):
                continue
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            if ts >= cutoff and rec.get("status") == "ok":
                counts[rec.get("provider")] = counts.get(rec.get("provider"), 0) + 1
    return counts


def pick_engines(config, role):
    roles = config.get("roles", {})
    if role not in roles:
        raise ValueError(f"未知岗位 {role}，可选：{sorted(roles)}")
    engines = [e for e in roles[role]["engines"]
               if is_enabled(config["providers"][e])]
    # 公平运用：同等合格引擎按近7天成功件数升序轮换，同数保留强项顺序。
    # 付费/专岗（中文终稿、复杂代码/任务）不机械轮换，避免为公平乱花钱或降质。
    if roles[role].get("fair_rotate", True):
        counts = usage_counts_7d()
        engines = [e for _, e in sorted(
            enumerate(engines), key=lambda x: (counts.get(x[1], 0), x[0]))]
    return engines


def model_for(config, role, provider):
    override = config.get("role_models", {}).get(role, {}).get(provider)
    return override or config["providers"][provider]["model"]


def build_url(provider_cfg):
    base = provider_cfg["base_url"]
    account_id = provider_cfg.get("account_id", "")
    if "{account_id}" in base:
        if not account_id:
            return None  # Cloudflare 需先在 providers.json 填 account_id（非密）
        base = base.replace("{account_id}", account_id)
    return base.rstrip("/") + "/chat/completions"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("redirect refused, verify the endpoint")


def call_provider_detailed(config, role, provider, prompt, dry_run=False,
                           max_tokens=None):
    """单引擎调用，返回 dict：status/text/model/latency_ms/usage。
    usage 原样保留响应里的 token 计数（没有则 None），供花费口径核对。"""
    started = time.monotonic()
    cfg = config["providers"][provider]
    model = model_for(config, role, provider)

    def done(status, text, usage=None):
        return {"status": status, "text": text, "provider": provider,
                "model": model, "usage": usage,
                "latency_ms": round((time.monotonic() - started) * 1000)}

    if not is_enabled(cfg):
        return done("skipped_disabled", (
            f"{cfg['display_name']} 已禁用（enabled=false）：未批准前不调用、不产生费用。"
            "启用前请改配置并设置环境变量。"))
    url = build_url(cfg)
    if dry_run:
        return done("dry_run",
                    f"[dry-run] 将调用 {provider} 模型 {model}，POST {url or '(缺 account_id)'}")
    api_key = os.environ.get(cfg.get("api_key_env", ""), "")
    if not api_key:
        return done("skipped_no_key", (
            f"{cfg['display_name']} 未设置环境变量 {cfg.get('api_key_env','(未配置)')}，跳过。"))
    if url is None:
        return done("error", f"{provider} 配置缺 account_id（非密信息，填进 providers.json）")
    payload = {"model": model,
               "messages": [{"role": "user", "content": prompt}]}
    if max_tokens:
        payload["max_tokens"] = int(max_tokens)
    # 引擎专属参数（如 DeepSeek 关 thinking、Groq 降推理强度），防推理 token 吃光上限导致空返回
    payload.update(cfg.get("extra_payload", {}))
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": "application/json",
                 "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 free-llm-aggregate-router/0.1"},
        method="POST")
    request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 429:
            return done("quota", f"{provider} 429 限流/额度用完，自动切换下一个引擎")
        if e.code in (401, 403):
            return done("auth_error", f"{provider} {e.code} 鉴权失败，停下报告，不切换掩盖")
        return done("error", f"{provider} HTTP {e.code}")
    except Exception as e:
        return done("error", f"{provider} 调用失败：{type(e).__name__}")
    usage = data.get("usage") if isinstance(data, dict) else None
    try:
        text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return done("error", f"{provider} 响应结构异常，未取到文本", usage)
    if not text or not str(text).strip():
        return done("error", f"{provider} 返回空文本", usage)
    return done("ok", str(text).strip(), usage)


def call_provider(config, role, provider, prompt, dry_run=False, max_tokens=None):
    """兼容旧接口：返回 (status, text_or_error)。"""
    r = call_provider_detailed(config, role, provider, prompt,
                               dry_run=dry_run, max_tokens=max_tokens)
    return r["status"], r["text"]


def run_role(config, role, prompt, dry_run=False, max_tokens=None,
             engines=None, log=True, step=None):
    """按岗位顺序试引擎；429/5xx/未连接自动切换，auth_error 立即停。
    engines 可覆盖顺序（流水线指定主引擎时用）；log=False 时由调用方记账。"""
    attempts = []
    for provider in (engines if engines is not None else pick_engines(config, role)):
        if not is_enabled(config["providers"][provider]):
            r = {"status": "skipped_disabled", "text": "已禁用，跳过",
                 "provider": provider, "model": model_for(config, role, provider),
                 "usage": None, "latency_ms": 0}
        else:
            r = call_provider_detailed(config, role, provider, prompt,
                                       dry_run=dry_run, max_tokens=max_tokens)
        attempt = {"provider": provider, "status": r["status"],
                   "model": r["model"], "latency_ms": r["latency_ms"],
                   "usage": r["usage"]}
        attempts.append(attempt)
        if log and not dry_run:
            log_usage({"role": role, "step": step, "provider": provider,
                       "model": r["model"], "status": r["status"],
                       "latency_ms": r["latency_ms"], "usage": r["usage"],
                       "tokens": normalize_tokens(r["usage"])})
        if r["status"] in ("ok", "dry_run"):
            return {"ok": True, "provider": provider, "text": r["text"],
                    "model": r["model"], "usage": r["usage"],
                    "latency_ms": r["latency_ms"], "attempts": attempts}
        if r["status"] == "auth_error":
            return {"ok": False, "provider": provider, "text": r["text"],
                    "model": r["model"], "usage": r["usage"],
                    "latency_ms": r["latency_ms"], "attempts": attempts}
    return {"ok": False, "provider": None,
            "text": "全部引擎不可用（未连接/额度用完/报错），请稍后重试或检查配置",
            "model": None, "usage": None, "latency_ms": None,
            "attempts": attempts}


RESET_NOTES = {
    "cloudflare": "00:00 UTC 重置",
    "gemini": "暂无（Google 不公开免费层日额度）",
    "groq": "按日重置（本地按 UTC 日计数）",
    "openrouter": "00:00 UTC 重置，失败请求也计数",
    "deepseek": "无日额度，按余额扣费",
}

DEEPSEEK_LOW_BALANCE_USD = 2.0
# deepseek-flash 官方价（2026-12 核实）：非高峰输入 $0.15/百万、输出 $0.60/百万；
# 高峰（周一至周五 01:00-04:00、06:00-10:00 UTC）双倍。估算未拆缓存命中价。
DEEPSEEK_PRICE = {"input_per_m": 0.15, "output_per_m": 0.60}


def deepseek_is_peak(dt):
    return dt.weekday() < 5 and (1 <= dt.hour < 4 or 6 <= dt.hour < 10)


def deepseek_today(records):
    """汇总今日 DeepSeek token 与估算费用（按每条记录时间判高峰/非高峰）。"""
    prompt = completion = total = 0
    cost = 0.0
    calls = 0
    for rec in records:
        if rec.get("provider") != "deepseek" or rec.get("status") not in SENT_STATUSES:
            continue
        tok = rec.get("tokens") or normalize_tokens(rec.get("usage"))
        if not tok:
            continue
        calls += 1
        p = tok.get("prompt_tokens") or 0
        c = tok.get("completion_tokens") or 0
        prompt += p
        completion += c
        total += tok.get("total_tokens") or (p + c)
        try:
            dt = datetime.fromisoformat(rec["ts"])
        except (KeyError, ValueError):
            dt = datetime.now(timezone.utc)
        mult = 2.0 if deepseek_is_peak(dt) else 1.0
        cost += mult * (p * DEEPSEEK_PRICE["input_per_m"]
                        + c * DEEPSEEK_PRICE["output_per_m"]) / 1_000_000
    return {
        "today_calls_with_usage": calls,
        "today_prompt_tokens": prompt,
        "today_completion_tokens": completion,
        "today_total_tokens": total,
        "today_est_cost_usd": round(cost, 6),
        "est_cost_note": ("估算：deepseek-flash 非高峰输入 $0.15/百万、输出 "
                          "$0.60/百万 token，高峰（周一至周五 01:00-04:00、"
                          "06:00-10:00 UTC）双倍，未拆缓存命中价；"
                          "实际扣费以 DeepSeek 账户余额为准"),
    }


def fetch_deepseek_balance(cfg):
    """只读 GET 余额接口。成功返回 dict，失败抛异常由调用方保留旧值。"""
    api_key = os.environ.get(cfg.get("api_key_env", ""), "")
    if not api_key:
        raise RuntimeError("missing api key env")
    request = urllib.request.Request(
        "https://api.deepseek.com/user/balance",
        headers={"User-Agent": "free-llm-aggregate-router/0.1",
                 "Authorization": f"Bearer {api_key}"},
        method="GET")
    with urllib.request.build_opener(NoRedirect()).open(request, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    infos = data.get("balance_infos") or []
    info = next((i for i in infos if i.get("currency") == "USD"),
                infos[0] if infos else {})
    def money(key):
        try:
            return float(info[key])
        except (KeyError, TypeError, ValueError):
            return None
    return {
        "balance_usd": money("total_balance"),
        "granted_usd": money("granted_balance"),
        "topped_up_usd": money("topped_up_balance"),
        "currency": info.get("currency", "USD"),
        "is_available": data.get("is_available"),
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "stale": False,
    }


def previous_deepseek_balance():
    try:
        with open(STATUS_PATH, encoding="utf-8") as f:
            doc = json.load(f)
        for e in doc.get("engines", []):
            if e.get("provider") == "deepseek" and e.get("balance"):
                return e["balance"]
    except (OSError, json.JSONDecodeError):
        pass
    return None


def quota_for(name, cfg, sent_today, records=()):
    """每引擎额度：能算 remaining 的算，算不了写 None（看板显示暂无）。"""
    limit = cfg.get("daily_limit")  # None = 暂无实证
    quota = {
        "limit": limit["value"] if limit else None,
        "unit": limit["unit"] if limit else None,
        "used_today": sent_today,
        "remaining": None,
        "reset": RESET_NOTES.get(name, "暂无"),
        "note": "used_today 为 usage.jsonl 本地已发请求计数，非官方账单",
    }
    if name in ("groq", "openrouter") and limit:
        quota["remaining"] = max(limit["value"] - sent_today, 0)
    elif name == "cloudflare":
        # 响应 usage 带 neurons 时按实数汇总；旧记录没有的按未知处理并注明
        neurons = [r["usage"]["neurons"] for r in records
                   if r.get("provider") == "cloudflare"
                   and isinstance(r.get("usage"), dict)
                   and isinstance(r["usage"].get("neurons"), (int, float))]
        quota["used_neurons_today"] = round(sum(neurons), 2) if neurons else None
        if neurons and limit:
            quota["remaining"] = round(limit["value"] - sum(neurons), 2)
            quota["note"] = ("remaining 按 usage.jsonl 记录的 neurons 汇总估算；"
                             "无 neurons 字段的旧记录未计入，官方用量为准")
        else:
            quota["note"] = ("暂无带 neurons 的用量记录，remaining 暂无；"
                             "used_today 只计已发请求数")
    elif name == "gemini":
        quota["note"] = "免费层日额度 Google 不公开，limit/remaining 暂无"
    elif name == "deepseek":
        quota["note"] = "付费 API 无日额度，看 balance 余额与今日 token 估算费用"
    return quota


def write_dashboard_status(config, fetch_balance=True):
    records = read_usage_records_today()
    usage = {}
    sent = {}
    for rec in records:
        if rec.get("status") == "ok":
            usage[rec["provider"]] = usage.get(rec["provider"], 0) + 1
        if rec.get("status") in SENT_STATUSES:
            sent[rec["provider"]] = sent.get(rec["provider"], 0) + 1
    engines = []
    online = 0
    enabled_total = 0
    disabled = 0
    for name, cfg in config["providers"].items():
        enabled = is_enabled(cfg)
        connected = bool(os.environ.get(cfg.get("api_key_env",""))) and enabled
        limit = cfg.get("daily_limit")  # None = 暂无实证
        if enabled:
            enabled_total += 1
            status = "online" if connected else "not_connected"
        else:
            disabled += 1
            status = "disabled"
        if connected:
            online += 1
        entry = {
            "provider": name,
            "display_name": cfg["display_name"],
            "enabled": enabled,
            "status": status,
            "today_requests": usage.get(name, 0),
            "daily_limit": limit["value"] if limit else None,
            "daily_limit_unit": limit["unit"] if limit else None,
            "daily_limit_display": (
                f"{limit['value']} {limit['unit']}" if limit else "暂无"
            ),
            "quota": quota_for(name, cfg, sent.get(name, 0), records),
        }
        if name == "deepseek":
            entry.update(deepseek_today(records))
            balance = None
            if fetch_balance and connected:
                try:
                    balance = fetch_deepseek_balance(cfg)
                except Exception as e:  # 查失败保留上次并标注，不编数
                    old = previous_deepseek_balance()
                    if old:
                        balance = {**old, "stale": True,
                                   "last_error": type(e).__name__}
                    else:
                        balance = {"balance_usd": None, "granted_usd": None,
                                   "topped_up_usd": None, "currency": "USD",
                                   "is_available": None, "checked_at": None,
                                   "stale": True,
                                   "last_error": type(e).__name__}
            elif not fetch_balance:
                balance = previous_deepseek_balance()
            entry["balance"] = balance
            bal = (balance or {}).get("balance_usd")
            if connected and bal is not None and bal < DEEPSEEK_LOW_BALANCE_USD:
                entry["status"] = "low_balance"
                entry["warning"] = (
                    f"DeepSeek 余额 ${bal:.2f} 低于 ${DEEPSEEK_LOW_BALANCE_USD:.0f}，"
                    "请自行决定是否充值（不自动充值）")
        engines.append(entry)
    status_doc = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "date_utc": today_utc(),
        "engines_online": online,
        # 分母只算启用中的（免费）引擎；禁用引擎单独显示，不冒充在岗
        "engines_total": enabled_total,
        "engines_configured_total": len(config["providers"]),
        "engines_disabled": disabled,
        "engines_note": (
            f"在岗 {online}/{enabled_total} 启用引擎"
            + (f"；另有 {disabled} 个已禁用待批准（DeepSeek 付费 API，"
               "未批准充值前不调用、零花费）" if disabled else "")
        ),
        "tasks_in_progress": 0,
        "tasks_done_today": sum(usage.values()),
        "tasks_note": "router 外部引擎调用计数；团队任务数以工作日志为准，分开标",
        "engines": engines,
    }
    with open(STATUS_PATH, "w", encoding="utf-8") as f:
        json.dump(status_doc, f, ensure_ascii=False, indent=2)
    return status_doc


def main():
    ap = argparse.ArgumentParser(description="免费多 AI 引擎调度")
    ap.add_argument("--role", default="fallback")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--dry-run", action="store_true", help="无 key 自测，不发请求")
    ap.add_argument("--status", action="store_true", help="只刷新 dashboard-status.json")
    ap.add_argument("--max-tokens", type=int, default=None, help="限制输出 token（DeepSeek 付费步必用）")
    args = ap.parse_args()

    config, cfg_name = load_config()
    if args.status:
        print(json.dumps(write_dashboard_status(config), ensure_ascii=False, indent=2))
        return 0
    if not args.prompt:
        print("缺 --prompt", file=sys.stderr)
        return 2
    result = run_role(config, args.role, args.prompt, dry_run=args.dry_run, max_tokens=args.max_tokens)
    print(json.dumps({"config": cfg_name, **result}, ensure_ascii=False, indent=2))
    write_dashboard_status(config)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

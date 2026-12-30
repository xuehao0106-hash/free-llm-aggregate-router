#!/usr/bin/env python3
"""多引擎流水线：初稿(Gemini) → 挑错审稿(Groq) → 中文终稿(DeepSeek) → 人工终审。

发挥各引擎优势（分工假设，跑一周用 usage 数据修正）：
- Gemini：多语言/长文初稿，免费。
- Groq：速度快、与初稿不同家，第一轮挑错，免费。
- OpenRouter/Cloudflare：前两步的免费备选（限流/报错自动切换）。
- DeepSeek：中文终稿把关，按 token 扣费，只在中文任务、免费产出之后调用；提示词限正文长度，max_tokens 上限留足推理余量（推理模型会先耗 token 再出正文，上限太低会空返回）。
- 人工：终审、核事实与红线、决定是否发布。外部引擎永不直接对外发布。

任一步失败自动跳过不中断：初稿全挂则任务回调用方；审稿挂则带着初稿走；
DeepSeek 挂则初稿即终稿候选。每步尝试都记 usage.jsonl（引擎/耗时/token/状态），
结束刷新 dashboard-status.json。不记提示词原文，外部引擎只喂任务本身。

用法：
  python3 pipeline.py --dry-run --task "写一条招募帖……"
  python3 pipeline.py --task "写一条招募帖……" --lang zh --out 交付/xxx.md
  python3 pipeline.py --task-file brief.txt --lang en --out out.md --no-deepseek
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import router

# Optional output guardrail: comma-separated phrases via env, empty by default.
BANNED_PHRASES = [x for x in os.environ.get("BANNED_PHRASES", "").split(",") if x]

DRAFT_ENGINES = ["gemini", "openrouter", "groq", "cloudflare"]
REVIEW_ENGINES = ["groq", "openrouter", "gemini", "cloudflare"]


def _try_engines(config, role, prompt, engines, step, dry_run, max_tokens):
    """逐个试引擎，任何失败（含 auth_error）都跳过继续，绝不中断流水线。"""
    attempts = []
    for provider in engines:
        if provider not in config["providers"]:
            continue
        r = router.call_provider_detailed(
            config, role, provider, prompt,
            dry_run=dry_run, max_tokens=max_tokens)
        attempt = {k: r[k] for k in
                   ("provider", "status", "model", "latency_ms", "usage")}
        if r["status"] not in ("ok", "dry_run"):
            attempt["error"] = r["text"][:200]
        attempts.append(attempt)
        if not dry_run:
            router.log_usage({
                "role": role, "step": step, "provider": provider,
                "model": r["model"], "status": r["status"],
                "latency_ms": r["latency_ms"], "usage": r["usage"],
                "tokens": router.normalize_tokens(r["usage"])})
        if r["status"] in ("ok", "dry_run"):
            return {"ok": True, "provider": provider, "text": r["text"],
                    "model": r["model"], "usage": r["usage"],
                    "latency_ms": r["latency_ms"], "attempts": attempts}
    return {"ok": False, "provider": None, "text": "", "model": None,
            "usage": None, "latency_ms": None, "attempts": attempts}


def run_pipeline(task, lang="zh", dry_run=False, use_deepseek=True,
                 draft_max_tokens=1200, review_max_tokens=900,
                 final_max_tokens=1000):
    config, _ = router.load_config()
    steps = []

    # 1) 初稿：Gemini 主力，免费备选自动切换
    draft_prompt = (
        "你是文案初稿作者。只输出文案正文，不要解释、不要多个版本。\n"
        f"任务：{task}")
    draft = _try_engines(config, "copywriting", draft_prompt,
                         DRAFT_ENGINES, "pipeline_draft", dry_run,
                         draft_max_tokens)
    steps.append({"step": "初稿", "role": "copywriting", **draft})
    if not draft["ok"]:
        return {"ok": False, "final": "", "steps": steps,
                "note": "初稿全部引擎失败，任务回调用方 本体做"}

    # 2) 挑错审稿：Groq 主力（与初稿不同家），只挑错不重写
    review_prompt = (
        "你是审稿人，只挑错、不重写全文。逐条列出：事实/数字错误、遗漏的"
        "任务要求、禁用词、语病、夸大承诺；没有问题就写「未发现硬伤」。\n"
        f"任务要求：{task}\n\n待审初稿：\n{draft['text']}")
    review = _try_engines(config, "review", review_prompt,
                          REVIEW_ENGINES, "pipeline_review", dry_run,
                          review_max_tokens)
    steps.append({"step": "挑错审稿", "role": "review", **review})
    review_text = review["text"] if review["ok"] else "（审稿步失败跳过，无意见）"

    # 3) 中文终稿：DeepSeek 把关（付费、限长）；非中文/禁用/失败则回退初稿
    final_text, final_provider = draft["text"], draft["provider"]
    if lang == "zh" and use_deepseek:
        final_prompt = (
            "你是中文终稿编辑。根据审稿意见润色初稿，只输出终稿正文，"
            "不要解释。严格保留任务中的价格、链接、网址等硬信息，"
            "不新增承诺，不使用禁用词。\n"
            f"任务要求：{task}\n\n初稿：\n{draft['text']}\n\n"
            f"审稿意见：\n{review_text}")
        final = _try_engines(config, "chinese_final", final_prompt,
                             ["deepseek"], "pipeline_chinese_final",
                             dry_run, final_max_tokens)
        steps.append({"step": "中文终稿", "role": "chinese_final", **final})
        if final["ok"] and not dry_run:
            final_text, final_provider = final["text"], "deepseek"
    else:
        steps.append({"step": "中文终稿", "role": "chinese_final",
                      "ok": False, "provider": None, "text": "",
                      "model": None, "usage": None, "latency_ms": None,
                      "attempts": [],
                      "note": "非中文任务或 --no-deepseek，跳过付费步"})

    if not dry_run:
        router.write_dashboard_status(config)
    return {"ok": True, "final": final_text, "final_provider": final_provider,
            "draft": draft["text"], "review": review_text, "steps": steps,
            "note": "人工终审：核事实、数字、链接、禁用词后再决定发布"}


def check_final(text, required):
    problems = [f"缺硬信息：{r}" for r in required if r not in text]
    problems += [f"含禁用词：{b}" for b in BANNED_PHRASES if b in text]
    return problems


def deepseek_cost(steps):
    """按 2026-12 核实价估算 DeepSeek 本次花费（USD）。
    高峰（周一至周五 01:00-04:00、06:00-10:00 UTC）双倍。实际扣费以账户为准，
    赠送余额优先抵扣时实付可能为 0。"""
    total_in = total_out = 0
    for s in steps:
        for a in s.get("attempts", []):
            if a["provider"] == "deepseek" and a.get("usage"):
                total_in += a["usage"].get("prompt_tokens", 0)
                total_out += a["usage"].get("completion_tokens", 0)
    now = datetime.now(timezone.utc)
    peak = now.weekday() < 5 and (1 <= now.hour < 4 or 6 <= now.hour < 10)
    mult = 2 if peak else 1
    cost = (total_in * 0.15 + total_out * 0.60) * mult / 1_000_000
    return {"input_tokens": total_in, "output_tokens": total_out,
            "peak": peak, "est_usd": round(cost, 6)}


def render_report(task, result, required):
    lines = [f"# 多引擎流水线产出（{datetime.now().strftime('%Y-%m-%d %H:%M')}）",
             "", f"任务：{task}", ""]
    for s in result["steps"]:
        lines.append(f"## {s['step']}（{s['role']}）")
        for a in s.get("attempts", []):
            usage = a.get("usage") or {}
            tok = (f"，tokens 入{usage.get('prompt_tokens', '?')}"
                   f"/出{usage.get('completion_tokens', '?')}"
                   if usage else "")
            lines.append(f"- {a['provider']} / {a['model']}：{a['status']}"
                         f"，{a['latency_ms']}ms{tok}"
                         + (f"（{a['error']}）" if a.get("error") else ""))
        if s.get("note"):
            lines.append(f"- {s['note']}")
        lines += ["", s.get("text") or "（无产出）", ""]
    cost = deepseek_cost(result["steps"])
    problems = check_final(result["final"], required) if result["ok"] else []
    lines += ["## 终稿（待 人工终审）", "", result["final"] or "（无）", "",
              "## 核对",
              f"- 终稿来源引擎：{result.get('final_provider')}",
              f"- DeepSeek 用量：入 {cost['input_tokens']} / 出 "
              f"{cost['output_tokens']} tokens，{'高峰' if cost['peak'] else '非高峰'}"
              f"价估算约 ${cost['est_usd']}（赠送余额抵扣时实付可能为 0）",
              f"- 硬信息/禁用词检查：{'通过' if not problems else '；'.join(problems)}",
              f"- {result['note']}", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="多引擎流水线")
    ap.add_argument("--task", default="")
    ap.add_argument("--task-file", default="")
    ap.add_argument("--lang", default="zh")
    ap.add_argument("--out", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-deepseek", action="store_true",
                    help="跳过付费中文终稿步")
    ap.add_argument("--require", action="append", default=[],
                    help="终稿必须包含的硬信息，可重复")
    args = ap.parse_args()
    task = args.task
    if args.task_file:
        task = open(args.task_file, encoding="utf-8").read().strip()
    if not task:
        print("缺 --task 或 --task-file", file=sys.stderr)
        return 2
    result = run_pipeline(task, lang=args.lang, dry_run=args.dry_run,
                          use_deepseek=not args.no_deepseek)
    report = render_report(task, result, args.require)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(report)
    print(report)
    print(json.dumps({"ok": result["ok"],
                      "final_provider": result.get("final_provider"),
                      "deepseek_cost": deepseek_cost(result["steps"])},
                     ensure_ascii=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

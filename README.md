# free-llm-aggregate-router

Aggregate multiple LLM providers behind role-based routing, with automatic
fallback when a provider is rate-limited, and local usage accounting.
Pure Python standard library — no dependencies.

Providers in the example config: Cloudflare Workers AI, Google Gemini,
Groq, OpenRouter (free models), GLM, and DeepSeek (paid, disabled by default).

## Quick start

```bash
cp providers.example.json providers.json
export GROQ_API_KEY=...        # keys come from environment variables only
export GEMINI_API_KEY=...
python3 router.py --dry-run --role copywriting --prompt "Write a tagline"
python3 router.py --role translation --prompt "Translate: hello"
python3 router.py --status
```

## How it works

- Roles (copywriting, translation, review, code, batch, fallback, ...)
  each list providers in preference order in `providers.json`.
- On HTTP 429 / quota / missing key, routing falls through to the next
  provider. On 401/403 it stops instead of masking an auth problem.
- Fair rotation: equally-qualified providers are ordered by successful
  calls in the last 7 days, so no single free tier gets hammered.
- Usage is appended to `usage.jsonl` (provider, model, status, tokens —
  never prompts, never keys). `dashboard-status.json` summarises today.
- `pipeline.py`: draft -> review -> optional final polish, each step
  independently falling back.
- `gateway.py`: optional local OpenAI-compatible HTTP gateway.
  Binds to 127.0.0.1 by default; set `CNP_GATEWAY_TOKEN` to require a
  bearer token. Do not expose it to untrusted networks.

## Security

- API keys are read from environment variables named by `api_key_env`
  in the config. Never commit keys or `providers.json` with secrets.
- Paid providers are disabled by default (`enabled: false`).

## Tests

```bash
python3 tests/test_router.py
python3 tests/test_gateway.py
```

## License

MIT — see LICENSE. This project is free and open source; there is no charge
to use it. You bring your own provider API keys via environment variables.

## About

Maintained by [ConsultNorthPlaza 北方咨询广场](https://consultnorthplaza.com)
— a multilingual virtual consulting-office platform with a free online study
room. Independent consultants can open an online office with a profile page,
directory listing and online booking: CAD $1/month for the first 2 months,
then CAD $29 + tax/month, cancel anytime. Business registration services are
currently available for Canada only.

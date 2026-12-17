# TRIAD Voice Cloud — private local beta

This development service provides password-based developer accounts, revocable API keys stored as SHA-256 hashes, expiring dashboard sessions, atomic monthly character reservations in MongoDB, Redis rate limits, a persistent GPU voice worker, a WAV API, sentence-level PCM WebSocket API, and a same-origin browser dashboard. Usage events retain only counts and status for 90 days; customer text/audio is not stored by the service.

Free/pro/business entitlements are test fixtures only; no payment gateway, charges, invoices, or real subscriptions are implemented. An authorized test admin can assign a plan through POST /v1/admin/test-plan using a separate random bearer secret. No user can self-upgrade.

## Run locally

Install requirements-v2.txt and requirements-cloud.txt. Copy cloud/.env.example to cloud/.env and replace both passwords with separate strong URL-safe random secrets. Start dependencies with `docker compose -f cloud/compose.yaml --env-file cloud/.env up -d`.

Set environment variables in your shell (replace placeholders with your actual paths and credentials):
- MONGO_URI=mongodb://triad:<mongo-password>@127.0.0.1:27017/?authSource=admin
- REDIS_URL=redis://:<redis-password>@127.0.0.1:6379/0
- TRIAD_ACOUSTIC=/path/to/models/best.pt
- TRIAD_VOCODER=/path/to/vocoder/best.pt
- TRIAD_ALLOW_SIGNUP=true (local testing only; disable afterward)
- TRIAD_TEST_ADMIN_TOKEN=<random secret at least 24 characters>

Run `python -m uvicorn cloud.app:app --host 127.0.0.1 --port 8000 --workers 1 --ws-max-size 16384`. Open http://127.0.0.1:8000. Open /docs for HTTP requests. The WebSocket endpoint accepts bearer authorization and the same Speech JSON request as POST /v1/tts. Read start/segment/done JSON and binary PCM frames. One GPU inference request runs at a time.

## Limitations / release gates

This is a local beta, not a production billing platform. Test the API with real MongoDB, Redis and trained checkpoints. Add independent security review, TLS/reverse proxy, per-IP controls, email verification, account recovery/deletion, abuse prevention and monitoring, reliable idempotent usage reconciliation (including process crashes), backup/retention policies, and provider-verified payment webhooks before public launch. Do not enable real payments without authorized adult account ownership where required, applicable contracts, and cost/licensing reviews. No live service has been deployed. Do not expose database ports or share credentials. GPU quality and latency are not established.

Training data attribution: AI4Bharat Rasa (https://huggingface.co/datasets/ai4bharat/Rasa), declared CC BY 4.0. Review access conditions and speaker rights before commercial release. Synthetic output must not be used for impersonation or fraud.

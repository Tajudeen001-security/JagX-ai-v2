# JagX AI V2 — GitHub Actions + Vercel deployment

## Hosting layout

- **Vercel project:** `jagx-ai-v2-api`
- **Git repository:** `Tajudeen001-security/JagX-ai-v2`
- **Production branch:** `main`
- **Vercel root directory:** `server`
- **Framework:** FastAPI
- **API entrypoint:** `app/main.py`
- **Function maximum duration:** 300 seconds
- **Database:** dedicated Neon PostgreSQL project, `JagX AI V2`
- **Background worker:** GitHub Actions workflow `.github/workflows/background-worker.yml`, scheduled every five minutes and also manually dispatchable.

Vercel serves the API. It does not run a permanent Python worker thread. The Vercel project sets `JAGX_ENABLE_BACKGROUND_JOBS=false`; the Actions worker imports the same application code and claims jobs from the shared PostgreSQL queue.

## Required GitHub Actions secret

In GitHub, open **Settings → Secrets and variables → Actions → New repository secret**:

| Name | Value |
| --- | --- |
| `JAGX_DATABASE_URL` | PostgreSQL connection URI for the dedicated Neon `JagX AI V2` database. Prefer the pooled connection string for serverless-friendly connection management. |

The worker intentionally fails closed when this secret is missing. It will not silently use a runner-local SQLite database.

## AI provider secrets

Add the provider credentials that are enabled for JagX AI to both:
- GitHub repository Actions secrets, so the worker can call the provider.
- Vercel project environment variables for `jagx-ai-v2-api`, so interactive API requests can call the same provider.

Supported optional secrets include `NVIDIA_API_KEY`, `OPENAI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, `TAVILY_API_KEY`, `SERPER_API_KEY`, `JAGX_X_BEARER_TOKEN`, and `JAGX_MAIL_API_KEY`.

For NVIDIA, set `NVIDIA_ENABLED=true` in Vercel and the GitHub Actions secret named `NVIDIA_ENABLED` (or adjust the workflow variable). Model names can be set as repository variables `NVIDIA_MODEL` and `NVIDIA_FAST_MODEL`.

Never commit provider credentials or put them in the mobile app.

## Vercel environment

The Vercel project has the following settings configured:
- `JAGX_DATABASE_URL`: encrypted Neon PostgreSQL URI.
- `JAGX_JWT_SECRET`: encrypted server-side session signing secret.
- `JAGX_ENABLE_BACKGROUND_JOBS=false`: disables the in-process worker.
- `JAGX_CORS_ORIGINS`: JagX AI website origins.
- SSO deployment protection is disabled for this API project so mobile and web clients can reach its public API routes.

Changing Vercel environment variables requires a new deployment to take effect.

## Job semantics

- Actions uses a concurrency group so two scheduled workers do not claim the same job.
- Each invocation recovers abandoned `running` jobs as `interrupted`, then claims at most one queued job.
- Interrupted jobs are never automatically replayed because they may have performed external side effects. Review the conversation before submitting a replacement.
- Pause/resume is cooperative at agent event boundaries. A paused job becomes queued on resume so another Actions runner can claim it if necessary.
- Scheduled workflows are best-effort and may start late during GitHub load. The normal schedule is every five minutes; use **Actions → JagX AI Background Worker → Run workflow** for an immediate run.

## Important limits

This is a low-cost serverless + scheduled-worker design, not a permanently running server. Vercel Functions have execution-duration limits; long synchronous chat or media requests may need a dedicated compute service later. GitHub scheduled workflows are not real-time and can be delayed. For higher throughput or consistently low latency, move the queue consumer to a dedicated always-on worker or managed queue.

## First deployment checklist

1. Add `JAGX_DATABASE_URL` to GitHub Actions secrets using the same Neon database already configured in Vercel.
2. Add the AI provider keys to GitHub Actions secrets and Vercel project environment variables.
3. Push to `main`; Vercel's Git integration deploys the backend project.
4. Wait for the Vercel deployment to become **Ready** and test `/api/health`.
5. Trigger the GitHub Actions worker manually once to verify the database connection and queue claim.
6. Set the mobile app API base to the verified Vercel production domain only after the first deployment is Ready.

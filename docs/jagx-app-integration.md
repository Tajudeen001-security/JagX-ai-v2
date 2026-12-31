# JagX AI V2 — local development and JagX app integration

This guide covers the V2 FastAPI + React workspace and the existing JagX AI website/mobile app.

## Architecture

- **V2 API:** FastAPI, normally on `http://127.0.0.1:8000`.
- **V2 web workspace:** React + TypeScript + Vite, normally on `http://127.0.0.1:5173`.
- **JagX AI website:** existing static site in the `wantajudeen/jagx-ai-app` repository. It calls the V2 API.
- **JagX AI Android/iOS app:** the Flutter client in that same app repository. It calls the same V2 API.
- **Inference:** local Ollama is the default; vLLM and llama.cpp are also supported. Hosted providers are optional.

V2 owns the agent loop, tools, conversations, memory, goals, approvals, media and Forge. The app remains the user-facing website/mobile shell.

## Run the V2 API locally

Python 3.11+ is recommended.

```bash
git clone https://github.com/Tajudeen001-security/JagX-ai-v2.git
cd JagX-ai-v2

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r server/requirements.txt
# Windows PowerShell:
Copy-Item .env.example .env
# macOS/Linux:
# cp .env.example .env
```

Create a root `.env` from `.env.example`. At minimum, set a unique JWT secret before exposing the API:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Copy the generated value into `JAGX_JWT_SECRET`. For local model inference, install Ollama, then run:

```bash
ollama pull qwen2.5:7b
ollama serve
```

Start the API in another terminal:

```bash
cd server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Check `http://127.0.0.1:8000/api/health`.

## Run the V2 React workspace locally

Open another terminal:

```bash
cd JagX-ai-v2/web
npm install
npm run dev
```

Visit `http://127.0.0.1:5173`. The Vite development proxy forwards `/api` to the local FastAPI server. Leave `VITE_JAGX_API_URL` blank for this setup. For a separately hosted frontend, copy `web/.env.example` to `web/.env.local` and set `VITE_JAGX_API_URL` to the API origin, without a trailing `/api` path.

## Run with Docker

With Docker Compose installed:

```bash
docker compose up --build
```

The Compose API service mounts persistent data in a named volume and points Ollama at the host machine through `host.docker.internal`. Set `OLLAMA_BASE_URL` and `OLLAMA_MODEL` in the shell or a root `.env` file to override the defaults. Do not commit real secrets or local `.env` files.

## Connect the existing JagX AI website

The static website's API origin is configurable in `runtime-config.js` in the `wantajudeen/jagx-ai-app` repository.

For local development, set:

```js
window.JAGX_CONFIG = {
  apiBase: "http://127.0.0.1:8000"
};
```

Serve the website from its repository root, for example:

```bash
python -m http.server 5174
```

The website's Supabase session access token is sent as a bearer token to `POST /api/chat`. V2 verifies that token against the configured Supabase Auth project, then maps the verified email to a V2 account. The client never sends a trusted user ID or email as proof of identity.

For this integration, configure the V2 backend's `JAGX_SUPABASE_URL` and `JAGX_SUPABASE_ANON_KEY` to the same Supabase project used by the app. These are public client/Auth verification settings; never use a service-role key. If you set `JAGX_CORS_ORIGINS` explicitly, include the app's website origin (production `https://jagxai.name.ng`, plus the local origin you serve from).

Unauthenticated web sessions use the rate-limited `/api/public-chat` fallback. Sign in to use private conversations and authenticated V2 features.

## Connect the Flutter app to local V2

The Flutter app already reads `JAGX_API_BASE` from its local, git-ignored `.env` file. Set the address for the device you are running:

```dotenv
# Android emulator talking to the development computer:
JAGX_API_BASE=http://10.0.2.2:8000

# iOS simulator / desktop app:
# JAGX_API_BASE=http://127.0.0.1:8000
```

Then run the app from `wantajudeen/jagx-ai-app` with your normal Flutter toolchain. A physical Android device must use the development computer's LAN IP address (and both devices must be on the same network); `127.0.0.1` on the phone means the phone itself.

When a user is signed in, the app sends the Supabase access token to V2's authenticated `/api/chat` route. Without a signed-in session it uses V2's rate-limited public chat route. Do not place server API keys, database passwords, or JWT signing secrets in Flutter assets or client-side environment files.

## Local developer checklist

- Start Ollama before starting V2 when you want local model inference.
- Keep root `.env`, app `.env`, API keys and signing secrets out of Git.
- Use a strong `JAGX_JWT_SECRET` outside throwaway local development.
- Use the correct local host address for the browser, Android emulator, iOS simulator or physical phone.
- Confirm `/api/health` before troubleshooting the website/mobile client.

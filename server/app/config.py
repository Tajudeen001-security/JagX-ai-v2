"""JagX v13 — central configuration, loaded from environment variables.

Design rule: **nothing here is required to start the app.** With an empty
environment JagX runs against a local Ollama on :11434 and needs no API key
from any company. The multimodal engine follows the same rule: every image,
vision and document capability has a local, key-free path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

APP_NAME = "JagX AI"
VERSION = "13.0.0"


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class ProviderConfig:
    """One OpenAI-compatible chat-completions endpoint.

    Local runtimes (ollama / llamacpp / vllm) need no API key at all — that is
    the whole point of the local-first chain.
    """

    name: str
    base_url: str
    api_key: str
    model: str
    local: bool = False
    supports_tools: bool = True

    @property
    def configured(self) -> bool:
        if not self.base_url:
            return False
        if self.local:
            return True
        return bool(self.api_key)


@dataclass
class Settings:
    app_name: str = APP_NAME
    version: str = VERSION

    # --- storage -------------------------------------------------------
    data_dir: Path = field(default_factory=lambda: Path(_env("JAGX_DATA_DIR", "data")))
    database_url: str = field(default_factory=lambda: _env("JAGX_DATABASE_URL", ""))

    # --- auth ----------------------------------------------------------
    jwt_secret: str = field(default_factory=lambda: _env("JAGX_JWT_SECRET", ""))
    # Public browser key is used only to ask Supabase Auth to validate a session.
    supabase_url: str = field(default_factory=lambda: _env("JAGX_SUPABASE_URL", "https://xxxyqzuwvavqsccnlkxa.supabase.co"))
    supabase_anon_key: str = field(default_factory=lambda: _env("JAGX_SUPABASE_ANON_KEY", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6Inh4eHlxenV3dmF2cXNjY25sa3hhIiwicm9sZSI6ImFub24iLCJpYXQiOjE3ODk1NjY4MDcsImV4cCI6MjEwNTE0MjgwN30.pd3D3ULeR90gM7HB8xAlERr8swUyc_aJaIxDqc-vH2Y"))
    jwt_algorithm: str = "HS256"
    jwt_ttl_hours: int = field(default_factory=lambda: _env_int("JAGX_JWT_TTL_HOURS", 24 * 14))
    allow_signup: bool = field(default_factory=lambda: _env_bool("JAGX_ALLOW_SIGNUP", True))
    allow_public_chat: bool = field(default_factory=lambda: _env_bool("JAGX_ALLOW_PUBLIC_CHAT", True))
    public_chat_hourly_limit: int = field(default_factory=lambda: _env_int("JAGX_PUBLIC_HOURLY", 20))

    # --- agent ---------------------------------------------------------
    max_steps: int = field(default_factory=lambda: _env_int("JAGX_MAX_STEPS", 12))
    max_tokens: int = field(default_factory=lambda: _env_int("JAGX_MAX_TOKENS", 2048))
    temperature: float = field(default_factory=lambda: _env_float("JAGX_TEMPERATURE", 0.4))
    request_timeout: float = field(default_factory=lambda: _env_float("JAGX_LLM_TIMEOUT", 120.0))
    tool_timeout: float = field(default_factory=lambda: _env_float("JAGX_TOOL_TIMEOUT", 30.0))
    max_history_messages: int = field(default_factory=lambda: _env_int("JAGX_MAX_HISTORY", 30))
    max_tool_output_chars: int = field(default_factory=lambda: _env_int("JAGX_MAX_TOOL_OUTPUT", 6000))
    critique_passes: int = field(default_factory=lambda: _env_int("JAGX_CRITIQUE_PASSES", 2))
    council_lanes: int = field(default_factory=lambda: _env_int("JAGX_COUNCIL_LANES", 3))

    # --- tools ---------------------------------------------------------
    tavily_api_key: str = field(default_factory=lambda: _env("TAVILY_API_KEY", ""))
    serper_api_key: str = field(default_factory=lambda: _env("SERPER_API_KEY", ""))
    x_api_bearer_token: str = field(default_factory=lambda: _env("JAGX_X_BEARER_TOKEN", ""))
    enable_web_tools: bool = field(default_factory=lambda: _env_bool("JAGX_ENABLE_WEB_TOOLS", True))
    # Read-only public Connect API access; all reads remain subject to Connect RLS.
    jagx_connect_supabase_url: str = field(default_factory=lambda: _env("JAGX_CONNECT_SUPABASE_URL", "https://fwjxhozxlucaywpavznu.supabase.co"))
    jagx_connect_anon_key: str = field(default_factory=lambda: _env("JAGX_CONNECT_SUPABASE_ANON_KEY", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImZ3anhob3p4bHVjYXl3cGF2em51Iiwicm9sZSI6ImFub24iLCJpYXQiOjE3ODE1ODcyNTIsImV4cCI6MjA5NzE2MzI1Mn0.RlyLyTfab2fe__AXpNbewKvb1mmeNs53IzLGLQwD75Y"))
    # Read-only access to public JagX Connect posts. The anon key remains subject to Connect RLS.
    jagx_connect_supabase_url: str = field(default_factory=lambda: _env("JAGX_CONNECT_SUPABASE_URL", "https://fwjxhozxlucaywpavznu.supabase.co"))
    jagx_connect_anon_key: str = field(default_factory=lambda: _env("JAGX_CONNECT_SUPABASE_ANON_KEY", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImZ3anhob3p4bHVjYXl3cGF2em51Iiwicm9sZSI6ImFub24iLCJpYXQiOjE3ODE1ODcyNTIsImV4cCI6MjA5NzE2MzI1Mn0.RlyLyTfab2fe__AXpNbewKvb1mmeNs53IzLGLQwD75Y"))

    # --- JagX Mail integration (server-side only) ----------------------
    jagx_mail_api_url: str = field(default_factory=lambda: _env("JAGX_MAIL_API_URL", "https://jagx-mail.vercel.app/api/v1/mail/send"))
    jagx_mail_api_key: str = field(default_factory=lambda: _env("JAGX_MAIL_API_KEY", ""))
    jagx_mail_allowed_user_ids: str = field(default_factory=lambda: _env("JAGX_MAIL_ALLOWED_USER_IDS", ""))

    # --- sandbox -------------------------------------------------------
    enable_code_execution: bool = field(default_factory=lambda: _env_bool("JAGX_ENABLE_CODE_EXECUTION", True))
    sandbox_timeout: int = field(default_factory=lambda: _env_int("JAGX_SANDBOX_TIMEOUT", 10))
    sandbox_memory_mb: int = field(default_factory=lambda: _env_int("JAGX_SANDBOX_MEMORY_MB", 512))
    sandbox_allow_network: bool = field(default_factory=lambda: _env_bool("JAGX_SANDBOX_ALLOW_NETWORK", False))
    piston_url: str = field(default_factory=lambda: _env("JAGX_PISTON_URL", ""))

    # --- embeddings ----------------------------------------------------
    embedding_backend: str = field(default_factory=lambda: _env("JAGX_EMBEDDING_BACKEND", "auto"))
    embedding_model: str = field(default_factory=lambda: _env("JAGX_EMBEDDING_MODEL", "all-MiniLM-L6-v2"))

    # --- multimodal: image generation (local, free, no API key) --------
    # Tier 1 is a local diffusers checkpoint or a local ComfyUI server.
    # Tier 2 is the built-in procedural renderer, which always works.
    image_model: str = field(default_factory=lambda: _env("JAGX_IMAGE_MODEL", "stabilityai/sd-turbo"))
    inpaint_model: str = field(default_factory=lambda: _env("JAGX_INPAINT_MODEL", ""))
    image_negative: str = field(
        default_factory=lambda: _env("JAGX_IMAGE_NEGATIVE", "blurry, low quality, watermark, text")
    )
    image_guidance: float = field(default_factory=lambda: _env_float("JAGX_IMAGE_GUIDANCE", 7.0))
    image_max_side: int = field(default_factory=lambda: _env_int("JAGX_IMAGE_MAX_SIDE", 1024))
    image_timeout: float = field(default_factory=lambda: _env_float("JAGX_IMAGE_TIMEOUT", 300.0))
    enable_diffusion_edit: bool = field(
        default_factory=lambda: _env_bool("JAGX_ENABLE_DIFFUSION_EDIT", True)
    )
    comfyui_url: str = field(default_factory=lambda: _env("JAGX_COMFYUI_URL", ""))
    comfyui_checkpoint: str = field(
        default_factory=lambda: _env("JAGX_COMFYUI_CHECKPOINT", "sd_xl_base_1.0.safetensors")
    )

    # --- multimodal: vision (local VLM on an OpenAI-compatible endpoint)
    vision_model: str = field(default_factory=lambda: _env("JAGX_VISION_MODEL", ""))
    vision_base_url: str = field(default_factory=lambda: _env("JAGX_VISION_BASE_URL", ""))
    vision_timeout: float = field(default_factory=lambda: _env_float("JAGX_VISION_TIMEOUT", 120.0))

    # --- multimodal: documents & OCR -----------------------------------
    ocr_timeout: float = field(default_factory=lambda: _env_float("JAGX_OCR_TIMEOUT", 60.0))
    doc_timeout: float = field(default_factory=lambda: _env_float("JAGX_DOC_TIMEOUT", 60.0))
    doc_max_chars: int = field(default_factory=lambda: _env_int("JAGX_DOC_MAX_CHARS", 40000))
    doc_max_bytes: int = field(default_factory=lambda: _env_int("JAGX_DOC_MAX_BYTES", 2_000_000))
    doc_max_rows: int = field(default_factory=lambda: _env_int("JAGX_DOC_MAX_ROWS", 500))
    upload_max_bytes: int = field(default_factory=lambda: _env_int("JAGX_UPLOAD_MAX_BYTES", 25_000_000))

    # --- http ----------------------------------------------------------
    cors_origins: list = field(default_factory=list)
    port: int = field(default_factory=lambda: _env_int("PORT", 8000))

    def __post_init__(self) -> None:
        raw = _env("JAGX_CORS_ORIGINS", "")
        self.cors_origins = [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]
        if not self.cors_origins:
            self.cors_origins = [
                "http://localhost:5173",
                "http://127.0.0.1:5173",
                "http://localhost:8000",
                "http://127.0.0.1:8000",
            ]
        if not self.jwt_secret:
            # Dev fallback only. Production must set JAGX_JWT_SECRET.
            self.jwt_secret = "dev-insecure-secret-change-me"
            self.jwt_is_default = True
        else:
            self.jwt_is_default = False

    # --- providers -----------------------------------------------------
    def providers(self) -> list[ProviderConfig]:
        """Ordered provider chain. **Local runtimes come first** so that a
        machine with Ollama running never needs a third-party key."""
        chain = [
            ProviderConfig(
                name="ollama",
                base_url=_env("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
                api_key=_env("OLLAMA_API_KEY", "ollama"),
                model=_env("OLLAMA_MODEL", "qwen2.5:7b"),
                local=True,
            ),
            ProviderConfig(
                name="llamacpp",
                base_url=_env("LLAMACPP_BASE_URL", "http://localhost:8080/v1"),
                api_key=_env("LLAMACPP_API_KEY", "local"),
                model=_env("LLAMACPP_MODEL", "local-gguf"),
                local=True,
            ),
            ProviderConfig(
                name="vllm",
                base_url=_env("VLLM_BASE_URL", "http://localhost:8000/v1"),
                api_key=_env("VLLM_API_KEY", "local"),
                model=_env("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
                local=True,
            ),
            # --- optional, pluggable, off unless a key is set -----------
            # NVIDIA-hosted free inference endpoints are the primary cloud providers.
            ProviderConfig(
                name="nvidia",
                base_url=_env("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
                api_key=_env("NVIDIA_API_KEY") if _env_bool("NVIDIA_ENABLED", False) else "",
                model=_env("NVIDIA_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
            ),
            ProviderConfig(
                name="nvidia_fast",
                base_url=_env("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
                api_key=_env("NVIDIA_API_KEY") if _env_bool("NVIDIA_ENABLED", False) else "",
                model=_env("NVIDIA_FAST_MODEL", "nvidia/nemotron-3.5-bolt-e4b"),
            ),
            ProviderConfig(
                name="openai",
                base_url=_env("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                api_key=_env("OPENAI_API_KEY"),
                model=_env("OPENAI_MODEL", "gpt-4o-mini"),
            ),
            ProviderConfig(
                name="groq",
                base_url=_env("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
                api_key=_env("GROQ_API_KEY"),
                model=_env("GROQ_MODEL", "llama-3.3-70b-versatile"),
            ),
            ProviderConfig(
                name="openrouter",
                base_url=_env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
                api_key=_env("OPENROUTER_API_KEY"),
                model=_env("OPENROUTER_MODEL", "qwen/qwen-2.5-72b-instruct"),
            ),
            ProviderConfig(
                name="deepseek",
                base_url=_env("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
                api_key=_env("DEEPSEEK_API_KEY"),
                model=_env("DEEPSEEK_MODEL", "deepseek-chat"),
            ),
        ]
        return [p for p in chain if p.configured]

    def provider_status(self) -> list[dict]:
        return [
            {"name": p.name, "model": p.model, "local": p.local, "configured": True}
            for p in self.providers()
        ]

    def local_providers(self) -> list[ProviderConfig]:
        return [p for p in self.providers() if p.local]

    @property
    def ollama_base_url(self) -> str:
        return _env("OLLAMA_BASE_URL", "http://localhost:11434/v1")


settings = Settings()

"""Configuration loaded from the environment (and an optional .env file).

On a Sprite, every *_API_URL points at a Sprites connector gateway URL and no
*_API_KEY is set: the gateway attaches credentials. Locally you can point the
URLs straight at the providers and set the keys instead.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def load_dotenv(path: str | os.PathLike[str]) -> None:
    """Load KEY=VALUE lines into os.environ without overriding existing values."""
    p = Path(path)
    if not p.is_file():
        return
    for raw in p.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _csv_ints(value: str) -> frozenset[int]:
    return frozenset(int(v) for v in value.replace(" ", "").split(",") if v)


def _flag(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Config:
    # Telegram (Custom API connector: base https://api.telegram.org, url_path /bot{token})
    telegram_api_url: str = ""
    webhook_secret: str = ""
    allowed_chat_ids: frozenset[int] = field(default_factory=frozenset)
    owner_chat_id: int | None = None

    # Guest mode: anyone can try the bundled demo/, but cannot open a real PR
    guest_mode: bool = False
    guest_daily_limit: int = 100          # chat messages per guest per day
    guest_global_daily_limit: int = 5000  # chat messages across all guests
    guest_code_daily_limit: int = 20
    guest_code_global_daily_limit: int = 500
    guest_search_daily_limit: int = 20
    guest_search_global_daily_limit: int = 300
    guest_repo_url: str = "https://github.com/coderhema/chit"
    guest_subdir: str = "demo"

    # LLM: NVIDIA NIM, OpenAI-compatible (Custom API connector, Bearer header)
    llm_api_url: str = "https://integrate.api.nvidia.com/v1"
    llm_api_key: str = ""
    llm_model: str = "moonshotai/kimi-k3.1-pro"
    embed_model: str = "snowflake/arctic-embed-l"
    mock_llm: bool = False
    # Small/fast model for greetings and short small talk (not coding tasks).
    fast_chat_model: str = "poolside/laguna-xs-2.1"
    # Faster model with tool calling for coding tasks. Probed 2026-11-30:
    # Lightning returned a native tool call in ~1s; Laguna in ~0.6s. Lightning
    # is used for coding quality. Per-request HTTP timeout is llm_timeout.
    code_chat_model: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    llm_timeout: float = 60

    # GitHub (OAuth connector)
    github_api_url: str = ""
    github_token: str = ""

    # Memory
    memory_backend: str = "auto"  # auto (Pinecone when connected, else local) | pinecone | local | off
    pinecone_api_url: str = ""
    pinecone_api_key: str = ""
    pinecone_index: str = "chit"
    pinecone_api_version: str = "2025-04"
    pinecone_embed_model: str = "multilingual-e5-large"  # Pinecone hosted inference, 1024-d

    # TypeSafe AI Jev (TypeSafeAI connector): calibrated risk check on diff cards
    typesafe_api_url: str = ""
    typesafe_api_key: str = ""
    jev_model: str = "jev-latest"

    # Apify (Apify connector): /read <url> fetches a page with the RAG Web Browser Actor
    apify_api_url: str = ""
    apify_api_key: str = ""

    # Runtime
    workspace_dir: Path = Path.home() / "chit-workspace"
    data_dir: Path = Path.home() / ".chit"
    port: int = 8080
    command_timeout: int = 180
    max_agent_steps: int = 15
    allow_file_urls: bool = False  # tests only: permit file:// clones
    stickers: bool = True  # owner can also toggle at runtime with /stickers
    public_url: str = ""  # https://chit-….sprites.app — used for Mini App links
    telegram_webapp_secret: str = ""  # hex HMAC key, not the bot token
    telegram_bot_token: str = ""  # local/tests only; Sprite uses telegram_webapp_secret
    coauthor_name: str = "Chit"
    coauthor_email: str = "chit-your-bot@users.noreply.github.com"
    coauthor_github: str = ""  # GitHub login (user or App bot) to credit with its avatar

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Config":
        e = dict(os.environ if env is None else env)
        g = e.get
        return cls(
            telegram_api_url=g("TELEGRAM_API_URL", "").rstrip("/"),
            webhook_secret=g("TELEGRAM_WEBHOOK_SECRET", ""),
            allowed_chat_ids=_csv_ints(g("ALLOWED_CHAT_IDS", "")),
            owner_chat_id=int(g("OWNER_CHAT_ID")) if g("OWNER_CHAT_ID", "").strip() else None,
            guest_mode=_flag(g("GUEST_MODE", "")),
            guest_daily_limit=int(g("GUEST_DAILY_LIMIT", "100")),
            guest_global_daily_limit=int(g("GUEST_GLOBAL_DAILY_LIMIT", "5000")),
            guest_code_daily_limit=int(g("GUEST_CODE_DAILY_LIMIT", "20")),
            guest_code_global_daily_limit=int(g("GUEST_CODE_GLOBAL_DAILY_LIMIT", "500")),
            guest_search_daily_limit=int(g("GUEST_SEARCH_DAILY_LIMIT", "20")),
            guest_search_global_daily_limit=int(g("GUEST_SEARCH_GLOBAL_DAILY_LIMIT", "300")),
            guest_repo_url=g("GUEST_REPO_URL", cls.guest_repo_url).rstrip("/"),
            guest_subdir=g("GUEST_SUBDIR", cls.guest_subdir).strip("/") or "demo",
            llm_api_url=g("LLM_API_URL", cls.llm_api_url).rstrip("/"),
            llm_api_key=g("LLM_API_KEY", ""),
            llm_model=g("LLM_MODEL", cls.llm_model),
            embed_model=g("EMBED_MODEL", cls.embed_model),
            mock_llm=_flag(g("MOCK_LLM", "")),
            fast_chat_model=g("FAST_CHAT_MODEL", cls.fast_chat_model).strip()
            or cls.fast_chat_model,
            code_chat_model=g("CODE_CHAT_MODEL", cls.code_chat_model).strip()
            or cls.code_chat_model,
            llm_timeout=float(g("LLM_TIMEOUT", str(cls.llm_timeout))),
            github_api_url=g("GITHUB_API_URL", "").rstrip("/"),
            github_token=g("GITHUB_TOKEN", ""),
            memory_backend=g("MEMORY_BACKEND", cls.memory_backend).lower(),
            pinecone_api_url=g("PINECONE_API_URL", "").rstrip("/"),
            pinecone_api_key=g("PINECONE_API_KEY", ""),
            pinecone_index=g("PINECONE_INDEX", cls.pinecone_index),
            pinecone_api_version=g("PINECONE_API_VERSION", cls.pinecone_api_version),
            pinecone_embed_model=g("PINECONE_EMBED_MODEL", cls.pinecone_embed_model),
            typesafe_api_url=g("TYPESAFE_API_URL", "").rstrip("/"),
            typesafe_api_key=g("TYPESAFE_API_KEY", ""),
            jev_model=g("JEV_MODEL", cls.jev_model).strip() or cls.jev_model,
            apify_api_url=g("APIFY_API_URL", "").rstrip("/"),
            apify_api_key=g("APIFY_API_KEY", ""),
            workspace_dir=Path(g("WORKSPACE_DIR", str(cls.workspace_dir))).expanduser(),
            data_dir=Path(g("DATA_DIR", str(cls.data_dir))).expanduser(),
            port=int(g("PORT", "8080")),
            command_timeout=int(g("COMMAND_TIMEOUT", "180")),
            max_agent_steps=int(g("MAX_AGENT_STEPS", "15")),
            allow_file_urls=_flag(g("ALLOW_FILE_URLS", "")),
            stickers=_flag(g("STICKERS", "on")),
            public_url=g("PUBLIC_URL", "").rstrip("/"),
            telegram_webapp_secret=g("TELEGRAM_WEBAPP_SECRET", "").strip(),
            telegram_bot_token=g("TELEGRAM_BOT_TOKEN", "").strip(),
            coauthor_github=g("CHIT_COAUTHOR_GITHUB", "").strip().lstrip("@"),
            coauthor_name=(g("CHIT_COAUTHOR_NAME", cls.coauthor_name).strip() or cls.coauthor_name),
            coauthor_email=(g("CHIT_COAUTHOR_EMAIL", cls.coauthor_email).strip()
                            or cls.coauthor_email),
        )

    @staticmethod
    def secret_names() -> list[str]:
        return ["LLM_API_KEY", "GITHUB_TOKEN", "PINECONE_API_KEY", "TELEGRAM_BOT_TOKEN",
                "NVIDIA_API_KEY", "NVIDIA_NIM_API_KEY", "OPENAI_API_KEY", "GH_TOKEN",
                "TYPESAFE_API_KEY", "APIFY_API_KEY", "APIFY_TOKEN"]

    def secrets_in_env(self) -> list[str]:
        """Names of provider credentials present in this process (should be empty on a Sprite)."""
        return [n for n in self.secret_names() if os.environ.get(n)]

"""Central config — loads from .env. Import `settings` everywhere."""
import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    # ClickHouse
    ch_host: str = os.getenv("CLICKHOUSE_HOST", "localhost")
    ch_port: int = int(os.getenv("CLICKHOUSE_PORT", "8443"))
    ch_user: str = os.getenv("CLICKHOUSE_USER", "default")
    ch_password: str = os.getenv("CLICKHOUSE_PASSWORD", "")
    ch_database: str = os.getenv("CLICKHOUSE_DATABASE", "vigil")
    # TLS: required for ClickHouse Cloud (port 8443); set false for a local
    # plain-HTTP server (port 8123).
    ch_secure: bool = os.getenv("CLICKHOUSE_SECURE", "true").lower() in ("1", "true", "yes")

    # Postgres
    pg_host: str = os.getenv("PG_HOST", "localhost")
    pg_port: int = int(os.getenv("PG_PORT", "5432"))
    pg_user: str = os.getenv("PG_USER", "postgres")
    pg_password: str = os.getenv("PG_PASSWORD", "")
    pg_database: str = os.getenv("PG_DATABASE", "postgres")
    pg_sslmode: str = os.getenv("PG_SSLMODE", "require")

    # Claude
    anthropic_key: str = os.getenv("ANTHROPIC_API_KEY", "")

    # Demo
    camera_id: str = os.getenv("CAMERA_ID", "demo-cam-1")
    person_id: str = os.getenv("PERSON_ID", "eleanor")
    fall_conf_threshold: float = float(os.getenv("FALL_CONF_THRESHOLD", "0.6"))


settings = Settings()

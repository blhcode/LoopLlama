from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    draft_model: str = Field(default="llama3.1:8b", alias="DRAFT_MODEL")
    verify_model: str | None = Field(default=None, alias="VERIFY_MODEL")
    max_self_check_loops: int = Field(default=3, alias="MAX_SELF_CHECK_LOOPS")
    confirmation_loops: int = Field(default=5, alias="CONFIRMATION_LOOPS")
    max_confirmation_attempts: int = Field(default=12, alias="MAX_CONFIRMATION_ATTEMPTS")
    min_quality_score: float = Field(default=0.85, alias="MIN_QUALITY_SCORE")
    min_confirmation_quality_score: float = Field(default=0.88, alias="MIN_CONFIRMATION_QUALITY_SCORE")
    strict_final_requires_confirmation: bool = Field(default=True, alias="STRICT_FINAL_REQUIRES_CONFIRMATION")
    ollama_chat_url: str = Field(default="http://192.168.1.233:11434/api/chat", alias="OLLAMA_CHAT_URL")

    stagnation_rounds_limit: int = Field(default=2, alias="STAGNATION_ROUNDS_LIMIT")
    min_quality_improvement_delta: float = Field(default=0.02, alias="MIN_QUALITY_IMPROVEMENT_DELTA")
    min_confidence_score: float = Field(default=0.6, alias="MIN_CONFIDENCE_SCORE")

    ddg_enabled: bool = Field(default=True, alias="DDG_ENABLED")
    ddg_timeout_seconds: float = Field(default=8.0, alias="DDG_TIMEOUT_SECONDS")
    request_timeout_seconds: float = Field(default=60.0, alias="REQUEST_TIMEOUT_SECONDS")

    @property
    def effective_verify_model(self) -> str:
        return self.verify_model or self.draft_model


settings = Settings()

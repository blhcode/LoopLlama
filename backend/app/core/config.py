from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    draft_model: str = Field(default="llama3.1:8b", alias="DRAFT_MODEL")
    verify_model: str | None = Field(default=None, alias="VERIFY_MODEL")
    max_self_check_loops: int = Field(default=5, alias="MAX_SELF_CHECK_LOOPS")
    confirmation_loops: int = Field(default=5, alias="CONFIRMATION_LOOPS")
    final_confirmation_loops: int = Field(default=5, alias="FINAL_CONFIRMATION_LOOPS")
    max_confirmation_attempts: int = Field(default=30, alias="MAX_CONFIRMATION_ATTEMPTS")
    max_final_confirmation_attempts: int = Field(default=30, alias="MAX_FINAL_CONFIRMATION_ATTEMPTS")
    min_quality_score: float = Field(default=0.94, alias="MIN_QUALITY_SCORE")
    min_confirmation_quality_score: float = Field(default=0.97, alias="MIN_CONFIRMATION_QUALITY_SCORE")
    min_final_confirmation_quality_score: float = Field(default=0.99, alias="MIN_FINAL_CONFIRMATION_QUALITY_SCORE")
    strict_final_requires_confirmation: bool = Field(default=True, alias="STRICT_FINAL_REQUIRES_CONFIRMATION")
    ollama_chat_url: str = Field(default="http://127.0.0.1:11434/api/chat", alias="OLLAMA_CHAT_URL")
    ollama_keep_alive: str = Field(default="30m", alias="OLLAMA_KEEP_ALIVE")

    stagnation_rounds_limit: int = Field(default=4, alias="STAGNATION_ROUNDS_LIMIT")
    min_quality_improvement_delta: float = Field(default=0.02, alias="MIN_QUALITY_IMPROVEMENT_DELTA")
    min_confidence_score: float = Field(default=0.90, alias="MIN_CONFIDENCE_SCORE")

    ddg_enabled: bool = Field(default=True, alias="DDG_ENABLED")
    ddg_timeout_seconds: float = Field(default=8.0, alias="DDG_TIMEOUT_SECONDS")
    request_timeout_seconds: float = Field(default=180.0, alias="REQUEST_TIMEOUT_SECONDS")

    # Optional: free tier at https://brave.com/search/api/ (2,000 queries/month)
    brave_search_api_key: str | None = Field(default=None, alias="BRAVE_SEARCH_API_KEY")

    @property
    def effective_verify_model(self) -> str:
        return self.verify_model or self.draft_model


settings = Settings()

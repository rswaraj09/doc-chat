from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db_name: str = "docchat"

    jwt_secret_key: str = "dev_secret_change_me"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 1440

    gemini_api_key: str = ""
    gemini_embed_model: str = "models/text-embedding-004"
    gemini_chat_model: str = "models/gemini-2.0-flash"

    chroma_persist_dir: str = "./chroma_store"

    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 5

    class Config:
        env_file = ".env"


settings = Settings()

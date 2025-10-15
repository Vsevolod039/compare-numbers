import os


class Config:
    # Логирование
    LOGLEVEL = os.getenv("LOGLEVEL", "INFO")



config = Config()

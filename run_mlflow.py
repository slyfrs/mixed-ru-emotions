import os
import subprocess

from dotenv import load_dotenv

# Загружаем .env из корня
load_dotenv()

db_url = os.getenv("DATABASE_URL")
if not db_url:
    raise ValueError("DATABASE_URL не найден в .env")

# Артефакты
artifact_root = os.getenv("MLFLOW_ARTIFACT_ROOT", "./mlruns")

cmd = [
    "mlflow",
    "server",
    "--backend-store-uri",
    db_url,
    "--default-artifact-root",
    artifact_root,
    "--host",
    "127.0.0.1",
    "--port",
    "5000",
]

print(f"Запуск MLflow с БД: {db_url.split('@')[-1]}")  # не светим пароль в логах
subprocess.run(cmd)

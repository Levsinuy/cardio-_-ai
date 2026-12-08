FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt asyncpg

COPY . .
EXPOSE 8000
# Прод-профиль: fail-fast при невалидной конфигурации (memory-бэкенды запрещены)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--loop", "asyncio"]

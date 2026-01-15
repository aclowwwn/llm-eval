FROM python:3.13-slim

WORKDIR /app

RUN pip install poetry

COPY pyproject.toml poetry.lock* /app/
RUN poetry config virtualenvs.create false && poetry install --only main

COPY llm_eval /app/llm_eval

CMD ["python", "-m", "uvicorn", "llm_eval.api:app", "--host", "0.0.0.0", "--port", "8000"]

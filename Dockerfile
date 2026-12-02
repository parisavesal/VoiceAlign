FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends espeak-ng && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY voicealign voicealign
COPY data data
COPY docs docs
RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
CMD ["uvicorn", "voicealign.app:app", "--host", "0.0.0.0", "--port", "8000"]

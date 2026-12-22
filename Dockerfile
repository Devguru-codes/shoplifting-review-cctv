FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY theft theft
COPY models models
RUN useradd -m app && mkdir events && chown -R app events models
USER app
CMD ["python", "-m", "theft.app", "--cameras", "cameras.json", "--host", "0.0.0.0"]

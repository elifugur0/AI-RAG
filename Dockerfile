FROM python:3.13-slim
WORKDIR /app
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt transformers==5.24.1 sentence-transformers==6.3.0
COPY backend backend
COPY frontend frontend
CMD ["python", "-u", "backend/app.py"]

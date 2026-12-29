FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY models/ models/
COPY src/ src/
COPY app/ app/

ENV PORT=7860
EXPOSE 7860

CMD ["python", "-m", "app.main"]

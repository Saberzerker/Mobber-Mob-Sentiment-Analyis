FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY app/ app/

ENV HF_MODEL_REPO=""
ENV STUDENT_MODEL_PATH=models/student.onnx
ENV VAE_MODEL_PATH=models/vae.onnx
ENV LSTM_MODEL_PATH=models/trajectory.onnx
ENV PORT=7860

EXPOSE 7860

CMD ["python", "-m", "app.main"]

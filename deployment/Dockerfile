# Base image with Python, PyTorch and CUDA already installed
FROM pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime

# Print logs immediately; store downloaded models in /models (the volume)
ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/models

# Folder inside the container where the app lives
WORKDIR /app

# Install dependencies first, so code changes don't trigger a reinstall
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of system/ (code, configs, prompts, templates, db/)
COPY . .

# The port uvicorn listens on inside the container
EXPOSE 8000

# Start the app with one worker (the model is loaded once, in memory)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
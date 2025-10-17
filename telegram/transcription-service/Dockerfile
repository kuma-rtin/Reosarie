FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/* \
    && ffmpeg -version

# Install uv
RUN pip install --no-cache-dir uv

# Copy project files
COPY transcription-service/pyproject.toml ./
COPY transcription-service/uv.lock ./
COPY transcription-service/src ./src

# Install dependencies
RUN uv sync --no-cache

# Create necessary directories
RUN mkdir -p /app/temp /app/logs

# Copy data folder
COPY data ./data

# Expose port
EXPOSE 8000

# Run the service with uvicorn
ENV PYTHONPATH=/app/src
CMD ["uv", "run", "python", "-m", "uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]

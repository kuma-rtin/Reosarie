FROM python:3.12-slim

# Set the working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y ffmpeg

# Copy the requirements file
COPY pyproject.toml ./
COPY uv.lock ./

# Install dependencies
RUN pip install --no-cache-dir uv
RUN uv sync --no-cache --group dev

# Copy the source code
COPY src/ ./src/

# Set environment variables
ENV PYTHONPATH=/app/src

# Command to run the bot
CMD ["uv", "run", "python", "-m", "src.main"]

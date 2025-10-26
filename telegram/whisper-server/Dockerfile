# Do not use the official whisper.cpp image as it does not support ARM64 architecture

# Multi-stage build for whisper.cpp server with automatic model conversion
# Stage 1: Python environment for model conversion
FROM python:3.12-slim AS model-builder

# Accept build arguments for model configuration
ARG BASE_MODEL=openai/whisper-base
ARG ADAPTER_NAME=kuma-rtin/whisper_swissdial-spc
ARG MODEL_OUTPUT_NAME=whisper_swissdial-spc

# Install system dependencies needed for conversion
RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install uv package manager
RUN pip install --no-cache-dir uv

# Set working directory
WORKDIR /build

# Copy conversion script and requirements
COPY convert_adapter_to_ggml.py .
COPY pyproject.toml .
COPY uv.lock .

# Install Python dependencies for conversion
RUN uv sync

# Run the conversion script with cleanup enabled
# This will download the base model, adapter, merge them, convert to ggml, and clean up
RUN uv run python convert_adapter_to_ggml.py \
    --model-name "${BASE_MODEL}" \
    --adapter-name "${ADAPTER_NAME}" \
    --save-dir "/build/models/" \
    --model-output-name "${MODEL_OUTPUT_NAME}" \
    --conversion-utils-dir "/build/conversion_utils" \
    --cleanup || (echo "Conversion failed. Check the error above." && exit 1)

# Stage 2: whisper.cpp server
FROM ubuntu:22.04

# Install dependencies
RUN apt-get update && apt-get install -y \
    git \
    ffmpeg \
    build-essential \
    cmake \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Clone and build whisper.cpp
WORKDIR /whispercpp
RUN git clone https://github.com/ggml-org/whisper.cpp.git .

RUN cmake -B build -DWHISPER_BUILD_SERVER=ON
RUN cmake --build build -j --config Release

# Set up server directory
WORKDIR /server
RUN mkdir -p /server/models

# Copy the converted ggml model from builder stage
ARG MODEL_OUTPUT_NAME=whisper_swissdial-spc
COPY --from=model-builder "/build/models/${MODEL_OUTPUT_NAME}.ggml" "/server/models/${MODEL_OUTPUT_NAME}.ggml"

# Start the whisper server
# TODO server does not support translation into other language than English. We need to modify the server code to add this feature.
ENV MODEL_OUTPUT_NAME=${MODEL_OUTPUT_NAME}
CMD /whispercpp/build/bin/whisper-server -debug -m /server/models/${MODEL_OUTPUT_NAME}.ggml --language de --host 0.0.0.0 --port 8080 --no-gpu --no-flash-attn

# Do not use the official whisper.cpp image as it does not support ARM64 architecture
# 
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

WORKDIR /server

# Start the whisper server
# TODO server does not support translation into other language than English. We need to modify the server code to add this feature.
ENTRYPOINT []
CMD ["/whispercpp/build/bin/whisper-server", "-debug", "-m", "/server/models/whisper_swissdial-spc.ggml", "--language", "de", "--host", "0.0.0.0", "--port", "8080", "--no-gpu", "--no-flash-attn"]

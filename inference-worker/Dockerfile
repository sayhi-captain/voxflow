# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder
WORKDIR /build

ARG INSTALL_ONNX=0
COPY requirements.txt /build/requirements.txt
RUN python3 -m venv /opt/venv && \
    if [ "${INSTALL_ONNX}" = "1" ]; then \
      /opt/venv/bin/pip install --no-cache-dir -r /build/requirements.txt && \
      find /opt/venv -type d -name "__pycache__" -exec rm -rf {} + && \
      find /opt/venv -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete && \
      rm -rf /opt/venv/lib/python3.12/site-packages/pip* /opt/venv/bin/pip*; \
    fi

FROM python:3.12-slim AS final
WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY server.py /app/server.py
RUN mkdir -p /run/voice /models

ENV PATH="/opt/venv/bin:${PATH}" \
    TZ=UTC \
    INFER_SOCKET=/run/voice/infer.sock \
    INFER_BACKEND=heuristic \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python3 -c "import socket, os, sys; s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.settimeout(2); s.connect(os.environ.get('INFER_SOCKET', '/run/voice/infer.sock')); s.sendall(b'GET /healthz HTTP/1.0\r\nHost: localhost\r\n\r\n'); data = s.recv(256); sys.exit(0 if b'200' in data else 1)"

ENTRYPOINT ["python3", "/app/server.py"]

# syntax=docker/dockerfile:1

FROM python:3.12-slim
WORKDIR /app

ARG INSTALL_ONNX=0
COPY requirements.txt /app/requirements.txt
RUN if [ "${INSTALL_ONNX}" = "1" ]; then \
      pip install --no-cache-dir -r /app/requirements.txt; \
    fi

COPY server.py test_server.py /app/
RUN mkdir -p /run/voice /models

ENV TZ=UTC \
    INFER_SOCKET=/run/voice/infer.sock \
    INFER_BACKEND=heuristic \
    PYTHONUNBUFFERED=1

HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=3 \
  CMD python3 -c "import socket, os, sys; s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.settimeout(2); s.connect(os.environ.get('INFER_SOCKET', '/run/voice/infer.sock')); s.sendall(b'GET /healthz HTTP/1.0\r\nHost: localhost\r\n\r\n'); data = s.recv(256); sys.exit(0 if b'200' in data else 1)"

ENTRYPOINT ["python3", "/app/server.py"]

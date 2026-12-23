# syntax=docker/dockerfile:1

ARG ENABLE_SILERO_ONNX=0
ARG ORT_VERSION=1.20.1
# Optional SHA-256 checksums for the downloaded ONNX Runtime archive. When
# non-empty, builder-1 verifies the downloaded tarball before extracting.
ARG ORT_SHA256_AMD64=""
ARG ORT_SHA256_ARM64=""

# ---- Builder (default: zero-CGO Alpine) -------------------------------------
FROM golang:1.24-alpine AS builder-0
WORKDIR /src

COPY go.mod go.sum ./
RUN go mod download

COPY cmd/ ./cmd/
COPY eval/ ./eval/
COPY internal/ ./internal/
COPY web/ ./web/

ARG GO_BUILD_TAGS=""
RUN mkdir -p /out /ort-lib && \
    CGO_ENABLED=0 go build -mod=readonly -tags "${GO_BUILD_TAGS}" -trimpath -ldflags="-s -w" -o /out/voxflow-server ./cmd/server && \
    CGO_ENABLED=0 go build -mod=readonly -tags "${GO_BUILD_TAGS}" -trimpath -ldflags="-s -w" -o /out/voxflow-replay ./cmd/replay && \
    CGO_ENABLED=0 go build -mod=readonly -tags "${GO_BUILD_TAGS}" -trimpath -ldflags="-s -w" -o /out/voxflow-calibrate ./cmd/calibrate && \
    CGO_ENABLED=0 go build -mod=readonly -tags "${GO_BUILD_TAGS}" -trimpath -ldflags="-s -w" -o /out/voxflow-synthpause ./cmd/synthpause && \
    CGO_ENABLED=0 go build -mod=readonly -tags "${GO_BUILD_TAGS}" -trimpath -ldflags="-s -w" -o /out/voxflow-llmprobe ./cmd/llmprobe

# ---- Builder (Silero ONNX: CGO + glibc ONNX Runtime) ------------------------
FROM golang:1.24-bookworm AS builder-1
ARG TARGETARCH
ARG ORT_VERSION=1.20.1
ARG ORT_SHA256_AMD64=""
ARG ORT_SHA256_ARM64=""
WORKDIR /src

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates tar pkg-config libopus-dev && \
    rm -rf /var/lib/apt/lists/* && \
    case "${TARGETARCH}" in \
      amd64) ORT_ARCH="x64"; ORT_SHA256="${ORT_SHA256_AMD64}" ;; \
      arm64) ORT_ARCH="aarch64"; ORT_SHA256="${ORT_SHA256_ARM64}" ;; \
      *) echo "Unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
    esac && \
    curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-${ORT_ARCH}-${ORT_VERSION}.tgz" \
      -o /tmp/ort.tgz && \
    if [ -n "${ORT_SHA256}" ]; then \
      echo "${ORT_SHA256}  /tmp/ort.tgz" | sha256sum -c - ; \
    fi && \
    tar -xzf /tmp/ort.tgz -C /tmp && \
    cp -a "/tmp/onnxruntime-linux-${ORT_ARCH}-${ORT_VERSION}/include/"* /usr/local/include/ && \
    cp -a "/tmp/onnxruntime-linux-${ORT_ARCH}-${ORT_VERSION}/lib/libonnxruntime.so"* /usr/local/lib/ && \
    mkdir -p /ort-lib && \
    cp -a "/tmp/onnxruntime-linux-${ORT_ARCH}-${ORT_VERSION}/lib/libonnxruntime.so"* /ort-lib/ && \
    ldconfig && \
    rm -rf /tmp/ort.tgz "/tmp/onnxruntime-linux-${ORT_ARCH}-${ORT_VERSION}"

COPY go.mod go.sum ./
RUN go mod download

COPY cmd/ ./cmd/
COPY eval/ ./eval/
COPY internal/ ./internal/
COPY web/ ./web/

ARG GO_BUILD_TAGS="silero_onnx,webrtc_opus"
RUN mkdir -p /out && \
    CGO_ENABLED=1 CGO_CFLAGS="-I/usr/local/include" CGO_LDFLAGS="-L/usr/local/lib -lonnxruntime" \
      go build -mod=readonly -tags "${GO_BUILD_TAGS}" -trimpath -ldflags="-s -w" -o /out/voxflow-server ./cmd/server && \
    CGO_ENABLED=1 CGO_CFLAGS="-I/usr/local/include" CGO_LDFLAGS="-L/usr/local/lib -lonnxruntime" \
      go build -mod=readonly -tags "${GO_BUILD_TAGS}" -trimpath -ldflags="-s -w" -o /out/voxflow-replay ./cmd/replay && \
    CGO_ENABLED=0 go build -mod=readonly -trimpath -ldflags="-s -w" -o /out/voxflow-calibrate ./cmd/calibrate && \
    CGO_ENABLED=0 go build -mod=readonly -trimpath -ldflags="-s -w" -o /out/voxflow-synthpause ./cmd/synthpause && \
    CGO_ENABLED=0 go build -mod=readonly -trimpath -ldflags="-s -w" -o /out/voxflow-llmprobe ./cmd/llmprobe

FROM builder-${ENABLE_SILERO_ONNX} AS builder

# ---- Runtime (default: Alpine) ----------------------------------------------
FROM alpine:3.21 AS runtime-0
RUN apk add --no-cache ca-certificates tzdata && mkdir -p /run/voice /app/out /models

# ---- Runtime (Silero ONNX: Debian slim + libonnxruntime) --------------------
FROM debian:bookworm-slim AS runtime-1
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates tzdata netcat-openbsd libopus0 && \
    rm -rf /var/lib/apt/lists/* && \
    mkdir -p /run/voice /app/out /models
COPY --from=builder /ort-lib/ /usr/local/lib/
RUN ldconfig

# ---- Final stage ------------------------------------------------------------
FROM runtime-${ENABLE_SILERO_ONNX} AS final
WORKDIR /app

COPY --from=builder /out/voxflow-server /usr/local/bin/voxflow-server
COPY --from=builder /out/voxflow-replay /usr/local/bin/voxflow-replay
COPY --from=builder /out/voxflow-calibrate /usr/local/bin/voxflow-calibrate
COPY --from=builder /out/voxflow-synthpause /usr/local/bin/voxflow-synthpause
COPY --from=builder /out/voxflow-llmprobe /usr/local/bin/voxflow-llmprobe
COPY config.example.json /app/config.example.json

ENV TZ=UTC \
    VOXFLOW_ADDR=0.0.0.0:8080 \
    VOXFLOW_INFER_SOCKET=/run/voice/infer.sock

EXPOSE 8080 8081/udp 8081/tcp

HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=3 \
  CMD nc -z 127.0.0.1 8080 || exit 1

ENTRYPOINT ["voxflow-server"]

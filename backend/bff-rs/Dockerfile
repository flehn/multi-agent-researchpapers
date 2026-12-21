# syntax=docker/dockerfile:1.7

# Stage 1: Build natively on the host platform ($BUILDPLATFORM) and cross-compile to linux/arm64.
# This avoids slow QEMU emulation on x86_64 CI runners while also working natively on Apple Silicon.
FROM --platform=$BUILDPLATFORM rust:1-bookworm AS builder

ARG TARGETARCH
ARG BUILDARCH

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
      pkg-config \
      cmake \
      ca-certificates \
    && if [ "$BUILDARCH" != "$TARGETARCH" ] && [ "$TARGETARCH" = "arm64" ]; then \
         apt-get install -y --no-install-recommends \
           gcc-aarch64-linux-gnu \
           g++-aarch64-linux-gnu \
           libc6-dev-arm64-cross; \
         rustup target add aarch64-unknown-linux-gnu; \
       fi \
    && rm -rf /var/lib/apt/lists/*

ENV CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
ENV CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc
ENV CXX_aarch64_unknown_linux_gnu=aarch64-linux-gnu-g++

# Cache dependency compilation separately from application source changes.
COPY Cargo.toml Cargo.lock* ./
RUN mkdir -p src && \
    echo 'pub fn _stub() {}' > src/lib.rs && \
    echo 'fn main() {}' > src/main.rs && \
    if [ "$BUILDARCH" != "$TARGETARCH" ] && [ "$TARGETARCH" = "arm64" ]; then \
      cargo build --release --target aarch64-unknown-linux-gnu; \
    else \
      cargo build --release; \
    fi && \
    rm -rf src

# Build the real Rust Edge BFF binary.
COPY src ./src
RUN touch src/lib.rs src/main.rs && \
    if [ "$BUILDARCH" != "$TARGETARCH" ] && [ "$TARGETARCH" = "arm64" ]; then \
      cargo build --release --target aarch64-unknown-linux-gnu && \
      cp target/aarch64-unknown-linux-gnu/release/paper-qa-bff /tmp/paper-qa-bff; \
    else \
      cargo build --release && \
      cp target/release/paper-qa-bff /tmp/paper-qa-bff; \
    fi

# Stage 2: Minimal linux/arm64 runtime + AWS Lambda Web Adapter (response streaming).
FROM --platform=linux/arm64 debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:0.9.1 /lambda-adapter /opt/extensions/lambda-adapter
COPY --from=builder /tmp/paper-qa-bff /usr/local/bin/paper-qa-bff

ENV PORT=8080
ENV AWS_LWA_PORT=8080
ENV AWS_LWA_INVOKE_MODE=response_stream
ENV AWS_LWA_READINESS_CHECK_PATH=/ping
ENV AWS_LWA_READINESS_CHECK_PORT=8080

EXPOSE 8080

CMD ["/usr/local/bin/paper-qa-bff"]

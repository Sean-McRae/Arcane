# Container image of Arcane for gfx1151, built from a pinned release tag.
# The image holds no model: mount an EXL3 pack or a Qwen4 checkpoint as a volume (docs/DOCKER.md).
ARG ARCANE_VERSION=v0.42.11
ARG ROCM_IMAGE=docker.io/rocm/dev-ubuntu-24.04:7.2.4

FROM ${ROCM_IMAGE} AS build
ARG ARCANE_VERSION
ARG ARCANE_REPO=https://github.com/Sean-McRae/Arcane.git
ARG BUILD_JOBS=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends git make cmake ninja-build python3 ca-certificates rocm-llvm-dev \
 && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch "${ARCANE_VERSION}" "${ARCANE_REPO}" /opt/arcane
WORKDIR /opt/arcane
# The Qwen4 engine uses the CMake/Ninja modular build (docs/QWEN4.md), matching the release binary.
RUN make -j "${BUILD_JOBS}" GPU_ARCH=gfx1151 engine \
 && cmake -S . -B build/qwen4 -G Ninja -DGPU_ARCH=gfx1151 -DQWEN4_MODEL_TARGET=ON \
 && ninja -C build/qwen4 -j "${BUILD_JOBS}" arcane_qwen4 \
 && cp build/qwen4/bin/arcane-qwen4 build/engine/arcane-qwen4 \
 && rm -rf build/engine/split build/qwen4 .git

FROM ${ROCM_IMAGE}
ARG ARCANE_VERSION
LABEL org.opencontainers.image.title="arcane" \
      org.opencontainers.image.version="${ARCANE_VERSION}" \
      org.opencontainers.image.source="https://github.com/Sean-McRae/Arcane" \
      org.opencontainers.image.licenses="Apache-2.0"
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/arcane /opt/arcane
RUN python3 -m venv /opt/arcane/.venv \
 && /opt/arcane/.venv/bin/pip install --no-cache-dir -r /opt/arcane/requirements-cpu.txt
WORKDIR /opt/arcane
ENV ARCANE_NO_UPDATE_CHECK=1
# The n-gram table stays in host memory, as in the documented run line (-e ARCANE_PLE_HOST=1). The engine default (0)
# puts it in GPU memory, where the 4.05 pack does not fit with its sessions.
ENV ARCANE_PLE_HOST=1
# Only this image sets the switch (docs/DOCKER.md). With it, --host 0.0.0.0 or :: starts with no API key.
ENV ARCANE_CONTAINER_OPEN_BIND=1
EXPOSE 8790
# Use the full docker run line in docs/DOCKER.md for the measured configuration.
# Arguments: the EXL3 pack directory, then the server options.
ENTRYPOINT ["/opt/arcane/.venv/bin/python", "-m", "server"]

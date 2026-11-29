ARG PYTHON_IMAGE=python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

FROM ${PYTHON_IMAGE} AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TORCH_HOME=/opt/torch

WORKDIR /build
RUN python -m venv /opt/venv && mkdir -p /opt/torch
ENV PATH=/opt/venv/bin:$PATH

# Pinned deps first so source edits keep this layer cached; CPU index keeps torch small
COPY requirements.lock ./
RUN pip install -r requirements.lock \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple

# Download the weights that the config names, so the container needs no network at start
COPY configs ./configs
RUN python -c "import yaml; from torchvision import models; \
m = yaml.safe_load(open('configs/model.yaml'))['model']; \
w = m.get('weights', 'IMAGENET1K_V1'); \
w and models.get_model_weights(m['name'])[w].get_state_dict(progress=False)"

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-deps .

FROM ${PYTHON_IMAGE} AS runtime

ENV PATH=/opt/venv/bin:$PATH \
    TORCH_HOME=/opt/torch \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    INFER_KIT_CONFIG=/app/configs/model.yaml
# Choose another config with INFER_KIT_CONFIG, not --config, so the healthcheck reads the same file

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

COPY --from=builder /opt/venv /opt/venv
# Writable so a mounted config with other weights can download them at start
COPY --from=builder --chown=10001:10001 /opt/torch /opt/torch
COPY configs /app/configs

WORKDIR /app
USER 10001:10001
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-m", "infer_kit.healthcheck"]

CMD ["infer-kit"]

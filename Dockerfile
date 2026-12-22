FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# CPU build of PyTorch keeps the image small; swap the index URL for a CUDA build on a GPU box.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision
COPY pyproject.toml README.md ./
COPY signalmind ./signalmind
RUN pip install --no-cache-dir -e ".[yolo,dev]"
COPY . .

ENTRYPOINT ["signalmind"]
CMD ["simulate"]

FROM python:3.11-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir -e ".[dev]" \
 && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
ENTRYPOINT ["telemetryaudit"]
CMD ["demo"]

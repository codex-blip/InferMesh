FROM python:3.12-slim
WORKDIR /srv
RUN pip install --no-cache-dir fastapi "uvicorn[standard]" \
    && useradd --create-home appuser
COPY mockprovider ./mockprovider
USER appuser
EXPOSE 9090
CMD ["uvicorn", "mockprovider.app:app", "--host", "0.0.0.0", "--port", "9090"]

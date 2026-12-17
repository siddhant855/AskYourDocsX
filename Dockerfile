FROM python:3.11-slim-bookworm
ARG WITH_OCR=0
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
    HF_HOME=/home/app/.cache/huggingface TOKENIZERS_PARALLELISM=false
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && if [ "$WITH_OCR" = "1" ]; then apt-get install -y --no-install-recommends tesseract-ocr; fi \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home --uid 1000 app
WORKDIR /home/app/AskYourDocsX
COPY locks/runtime-linux-py311.txt requirements-ocr.txt ./
RUN python -m pip install --no-cache-dir -r runtime-linux-py311.txt \
    && if [ "$WITH_OCR" = "1" ]; then python -m pip install --no-cache-dir -r requirements-ocr.txt; fi \
    && python -m pip check
COPY --chown=app:app . .
USER app
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD python -c "from urllib.request import urlopen; assert urlopen('http://127.0.0.1:8501/_stcore/health',timeout=3).status==200"
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]

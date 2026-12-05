FROM python:3.12-slim

# ffmpeg decodes the audio; libsndfile is needed by librosa's audio helpers.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# The CPU build of torch first (the default wheel drags in gigabytes of GPU libraries), then
# the rest. Kept in its own layer so a code change doesn't reinstall them.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
# Build with --build-arg WITH_YTDLP=1 to be able to fetch YouTube / SoundCloud (piano-radio).
ARG WITH_YTDLP=0
RUN pip install --no-cache-dir . \
    && if [ "$WITH_YTDLP" = "1" ]; then pip install --no-cache-dir yt-dlp; fi

# The model (about 350 MB) is downloaded on first start into /models. Mount a volume there
# so it is only downloaded once.
ENV HF_HOME=/models \
    AUDIO_ANALYZER_HOST=0.0.0.0 \
    AUDIO_ANALYZER_PORT=8765 \
    AUDIO_ANALYZER_QUANTIZE=1 \
    PYTHONUNBUFFERED=1
RUN useradd --system --create-home app && mkdir /models && chown app /models
USER app
VOLUME /models

EXPOSE 8765
# /health answers at once (status "loading" until the model is in memory), so this only
# checks that the service is up.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os,urllib.request as u; u.urlopen('http://127.0.0.1:%s/health' % os.environ.get('AUDIO_ANALYZER_PORT','8765'), timeout=4)"

CMD ["python", "-m", "audio_analyzer", "serve"]

FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

# The agent image contains the photograph and nothing else: no scene graph,
# no answer key, no sealed manifest.
RUN useradd --create-home --uid 1000 agent
WORKDIR /app
COPY assets/board_a.png /app/board_a.png
COPY assets/board_b.png /app/board_b.png
RUN chmod 0644 /app/*.png && chown -R agent:agent /app
USER agent
ENV PYTHONUNBUFFERED=1

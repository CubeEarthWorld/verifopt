FROM ubuntu:24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    why3 z3 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && why3 config detect

WORKDIR /work
ENTRYPOINT ["why3"]

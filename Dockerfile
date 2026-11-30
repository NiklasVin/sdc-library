FROM dolfinx/dolfinx:v0.10.0-r1-amd64

ARG REPO_URL="https://github.com/NiklasVin/sdc-library.git"

#RUN apt-get update && apt-get install -y --no-install-recommends git
RUN apt-get update && apt-get install -y --no-install-recommends bc

WORKDIR /workspace

RUN git clone "https://github.com/NiklasVin/sdc-library.git" /workspace/repo

WORKDIR /workspace/repo

RUN pip install --no-cache-dir qmat sympy && \
    pip install --no-cache-dir --no-build-isolation --no-deps -e .

CMD ["/bin/bash"]

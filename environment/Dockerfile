# CPU-only rebuild of the container the analysis ran in (originally a CUDA container).
# Build from this folder:  docker build -t allergy-rnr .   Run:  docker run -p 8888:8888 -v "$PWD/..":/work allergy-rnr
# Old container: Ubuntu 20.04, packages installed into Ubuntu's system Python (3.8).
# Same OS and same Python here, so every pinned version in requirements-cpu-full.txt installs as before.
FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=America/Denver \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    # Hide any GPU on the host (e.g. an AMD card) so nothing tries to start CUDA.
    CUDA_VISIBLE_DEVICES="" \
    # TensorFlow's wheel is built with CUDA and logs "could not find cuda drivers" on CPU; harmless.
    TF_CPP_MIN_LOG_LEVEL=2

# python3 / python3-pip / python3-dev: Ubuntu 20.04's Python 3.8, as in the old container.
# python3-apt: the apt version of the python-apt package the converter left out.
# libgomp1: OpenMP runtime for LightGBM, XGBoost, CatBoost.
# build-essential, git: for any package that has to compile or comes from git.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev python3-apt python-is-python3 \
        libgomp1 build-essential git ca-certificates tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work
COPY requirements-cpu-full.txt ./
RUN python3 -m pip install -r requirements-cpu-full.txt

# Add back any non-CUDA environment variables you need from env_snapshot/env_vars.txt
# (skip CUDA_*, NVIDIA_*, NCCL_*, LD_LIBRARY_PATH entries for /usr/local/cuda, and any secrets).

EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--notebook-dir=/work"]

# Added after the source container was captured
RUN python3 -m pip install feature_engine==1.6.2 shap==0.44.1 \
        numba==0.58.1 llvmlite==0.41.1 slicer==0.0.7 cloudpickle==3.1.3

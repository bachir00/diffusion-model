#!/bin/bash
set -e

echo "===================================="
echo "🚀 BOOTSTRAP DIFFUSION TRAINING NODE (CPU)"
echo "===================================="

# --------- VARIABLES ---------
USER=ubuntu
WORKDIR=/home/ubuntu/diffusion_project
PYTHON=python3
VENV=$WORKDIR/venv

# --------- SYSTEM UPDATE ---------
echo "[1/8] System update"
sudo apt-get update -y
sudo apt-get upgrade -y

# --------- BASIC TOOLS ---------
echo "[2/8] Installing base tools"
sudo apt-get install -y \
    git \
    wget \
    curl \
    unzip \
    htop \
    tmux \
    build-essential \
    software-properties-common

# --------- PYTHON ---------
echo "[3/8] Installing Python & pip"
sudo apt-get install -y python3 python3-pip python3-venv

# --------- PROJECT DIR ---------
echo "[4/8] Creating project directory"
mkdir -p $WORKDIR
sudo chown -R $USER:$USER $WORKDIR

# --------- PYTHON VENV ---------
echo "[5/8] Creating Python virtual environment"
sudo -u $USER $PYTHON -m venv $VENV

# --------- ACTIVATE VENV ---------
source $VENV/bin/activate
pip install --upgrade pip wheel setuptools

# --------- PYTORCH CPU ONLY ---------
echo "[6/8] Installing PyTorch CPU version"
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# --------- REQUIRED LIBS ---------
echo "[7/8] Installing training dependencies"
pip install \
    transformers \
    tqdm \
    numpy \
    pillow \
    sentencepiece \
    accelerate \
    safetensors

# --------- DONE ---------
echo "===================================="
echo "✅ ENVIRONMENT READY (CPU)"
echo "👉 Activate with: source $VENV/bin/activate"
echo "===================================="

#installer torch après dans le venv
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install tqdm transformers


# #!/bin/bash
# set -e

# echo "===================================="
# echo "🚀 BOOTSTRAP DIFFUSION TRAINING NODE"
# echo "===================================="

# # --------- VARIABLES ---------
# USER=ubuntu
# WORKDIR=/home/ubuntu/diffusion_project
# PYTHON=python3
# VENV=$WORKDIR/venv

# # --------- SYSTEM UPDATE ---------
# echo "[1/8] System update"
# apt-get update -y
# apt-get upgrade -y

# # --------- BASIC TOOLS ---------
# echo "[2/8] Installing base tools"
# apt-get install -y \
#     git \
#     wget \
#     curl \
#     unzip \
#     htop \
#     tmux \
#     build-essential \
#     software-properties-common

# # --------- PYTHON ---------
# echo "[3/8] Installing Python & pip"
# apt-get install -y python3 python3-pip python3-venv

# # --------- CUDA CHECK ---------
# echo "[4/8] Checking CUDA"
# nvidia-smi || echo "⚠️ CUDA driver not ready yet"

# # --------- PROJECT DIR ---------
# echo "[5/8] Creating project directory"
# mkdir -p $WORKDIR
# chown -R $USER:$USER $WORKDIR

# # --------- PYTHON VENV ---------
# echo "[6/8] Creating Python virtual environment"
# sudo -u $USER $PYTHON -m venv $VENV

# # --------- ACTIVATE VENV ---------
# source $VENV/bin/activate

# pip install --upgrade pip wheel setuptools

# # --------- PYTORCH (CUDA) ---------
# echo "[7/8] Installing PyTorch + CUDA"
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# # --------- REQUIRED LIBS ---------
# echo "[8/8] Installing training dependencies"
# pip install \
#     transformers \
#     tqdm \
#     numpy \
#     pillow \
#     sentencepiece \
#     accelerate \
#     safetensors

# # --------- CUDA OPTIMIZATION ---------
# echo "[OPT] Enabling CUDA optimizations"
# echo "export TORCH_CUDNN_V8_API_ENABLED=1" >> /home/ubuntu/.bashrc
# echo "export TF32_OVERRIDE=0" >> /home/ubuntu/.bashrc

# # --------- DONE ---------
# echo "===================================="
# echo "✅ ENVIRONMENT READY"
# echo "👉 Activate with: source $VENV/bin/activate"
# echo "===================================="

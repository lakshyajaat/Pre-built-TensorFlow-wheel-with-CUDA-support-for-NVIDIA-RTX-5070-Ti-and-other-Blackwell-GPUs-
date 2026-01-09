# TensorFlow 2.20 for NVIDIA RTX 5070 Ti (Blackwell Architecture)

Pre-built TensorFlow wheel with CUDA support for NVIDIA RTX 5070 Ti and other Blackwell GPUs (Compute Capability 12.0).

## Overview

This is a custom-compiled TensorFlow build specifically optimized for NVIDIA's Blackwell architecture GPUs. The official TensorFlow releases do not yet support compute capability 12.0, which is required for RTX 50-series GPUs.

## Supported Hardware

| GPU | Architecture | Compute Capability | Status |
|-----|--------------|-------------------|--------|
| RTX 5090 | Blackwell | 12.0 | Supported |
| RTX 5080 | Blackwell | 12.0 | Supported |
| RTX 5070 Ti | Blackwell | 12.0 | Tested |
| RTX 5070 | Blackwell | 12.0 | Supported |

## System Requirements

### Operating System
- Ubuntu 24.04 LTS (tested)
- Other Linux distributions with glibc 2.35+

### CUDA Requirements
- **CUDA Toolkit**: 12.8 or higher
- **NVIDIA Driver**: 580.x or higher
- **cuDNN**: 9.x (included via pip packages)

### Python
- Python 3.12

## Dependencies

```
absl-py>=1.0.0
astunparse>=1.6.0
flatbuffers>=24.3.25
gast>=0.2.1
google-pasta>=0.1.1
grpcio>=1.24.3
h5py>=3.11.0
keras>=3.10.0
libclang>=13.0.0
ml-dtypes>=0.5.1
numpy>=1.26.0
opt-einsum>=2.3.2
packaging
protobuf>=5.28.0
requests>=2.21.0
setuptools
six>=1.12.0
tensorboard~=2.20.0
termcolor>=1.1.0
typing_extensions>=3.6.6
wrapt>=1.11.0
```

## Installation

### Step 1: Install CUDA Toolkit 12.8

```bash
# Download and install CUDA 12.8 from NVIDIA
wget https://developer.download.nvidia.com/compute/cuda/12.8.0/local_installers/cuda_12.8.0_570.86.10_linux.run
sudo sh cuda_12.8.0_570.86.10_linux.run
```

### Step 2: Set Environment Variables

Add to your `~/.bashrc`:

```bash
export PATH=/usr/local/cuda-12.8/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH
export CUDA_HOME=/usr/local/cuda-12.8
```

Then reload:
```bash
source ~/.bashrc
```

### Step 3: Create Virtual Environment

```bash
python3.12 -m venv ml-env
source ml-env/bin/activate
```

### Step 4: Install cuDNN (via pip)

```bash
pip install nvidia-cudnn-cu12 nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-curand-cu12 nvidia-cusolver-cu12 nvidia-cusparse-cu12 nvidia-nccl-cu12 nvidia-nvjitlink-cu12
```

### Step 5: Install TensorFlow Wheel

```bash
pip install tensorflow-2.20.0.dev0+selfbuilt-cp312-cp312-linux_x86_64.whl
```

### Step 6: Configure Library Path for cuDNN

Add pip-installed cuDNN to library path:

```bash
export LD_LIBRARY_PATH="/usr/local/cuda-12.8/lib64:$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cudnn/lib:$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/nvjitlink/lib:$LD_LIBRARY_PATH"
```

## Verification

```python
import tensorflow as tf

print('TensorFlow Version:', tf.__version__)
print('GPUs Available:', tf.config.list_physical_devices('GPU'))

# Test GPU computation
with tf.device('/GPU:0'):
    a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
    b = tf.constant([[5.0, 6.0], [7.0, 8.0]])
    c = tf.matmul(a, b)
    print('GPU Computation Result:', c.numpy())
```

Expected output:
```
TensorFlow Version: 2.20.0-dev0+selfbuilt
GPUs Available: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
GPU Computation Result: [[19. 22.]
 [43. 50.]]
```

## Jupyter Notebook Configuration

For Jupyter notebooks, create a kernel with CUDA environment:

Edit `~/.local/share/jupyter/kernels/<kernel-name>/kernel.json`:

```json
{
  "argv": [
    "/path/to/your/venv/bin/python",
    "-m",
    "ipykernel_launcher",
    "-f",
    "{connection_file}"
  ],
  "display_name": "Python (TensorFlow GPU)",
  "language": "python",
  "env": {
    "LD_LIBRARY_PATH": "/usr/local/cuda-12.8/lib64:/path/to/venv/lib/python3.12/site-packages/nvidia/cudnn/lib:/path/to/venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib",
    "CUDA_HOME": "/usr/local/cuda-12.8"
  }
}
```

## Build Configuration

This wheel was built with:

| Setting | Value |
|---------|-------|
| TensorFlow Version | 2.20.0 |
| CUDA Compute Capability | 12.0 |
| CUDA Version (hermetic) | 12.5 |
| cuDNN Version | 9.3 |
| Python Version | 3.12 |
| Compiler | Clang 18 |
| Build System | Bazel 7.4.1 |
| Host OS | Ubuntu 24.04 |

## Building from Source

If you want to build TensorFlow yourself:

```bash
# Install Bazelisk
curl -fsSL https://github.com/bazelbuild/bazelisk/releases/download/v1.25.0/bazelisk-linux-amd64 -o bazelisk
chmod +x bazelisk
sudo mv bazelisk /usr/local/bin/bazel

# Install Clang
sudo apt-get install -y clang lld

# Clone TensorFlow
git clone --depth 1 --branch v2.20.0 https://github.com/tensorflow/tensorflow.git
cd tensorflow

# Configure
export PYTHON_BIN_PATH="/path/to/python"
export TF_NEED_CUDA=1
export TF_CUDA_COMPUTE_CAPABILITIES="12.0"
export TF_NEED_CLANG=1
export CLANG_COMPILER_PATH=/usr/bin/clang
python configure.py

# Edit .tf_configure.bazelrc to set compute capability:
# build:cuda --repo_env HERMETIC_CUDA_COMPUTE_CAPABILITIES="12.0"

# Build
bazel build --config=opt --config=cuda_wheel //tensorflow/tools/pip_package:wheel --repo_env=WHEEL_NAME=tensorflow

# Install
pip install bazel-bin/tensorflow/tools/pip_package/wheel_house/tensorflow-*.whl
```

## Known Issues

1. **PTX JIT Compilation Warning**: You may see a warning about CUDA kernels being JIT-compiled from PTX. This is normal for new GPU architectures and only affects the first run (kernels are cached afterward).

2. **First Run Slow**: The first execution may take several minutes as CUDA kernels are compiled for your GPU.

## Troubleshooting

### GPU Not Detected

1. Check NVIDIA driver: `nvidia-smi`
2. Verify CUDA installation: `nvcc --version`
3. Check LD_LIBRARY_PATH includes CUDA and cuDNN paths

### Import Errors

Ensure all dependencies are installed:
```bash
pip install tensorflow[and-cuda]
```

### Memory Errors

Set memory growth to prevent TensorFlow from allocating all GPU memory:
```python
gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
```

## License

This build is distributed under the GNU General Public License v3.0. See LICENSE file for details.

TensorFlow is licensed under the Apache License 2.0.

## Credits

- TensorFlow: https://github.com/tensorflow/tensorflow
- NVIDIA CUDA: https://developer.nvidia.com/cuda-toolkit

## Changelog

### v1.0.0 (2026-01-10)
- Initial release
- TensorFlow 2.20.0 compiled for compute capability 12.0
- Tested on NVIDIA RTX 5070 Ti

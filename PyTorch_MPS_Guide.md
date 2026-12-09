# Apple M4 Pro Mac mini: Deep Learning and AI/ML Workstation

## 1. Executive summary

The objective is a personal AI engineering laboratory for graduate-level deep learning, particularly the Carnegie Mellon University (CMU) AI Engineering Fundamentals graduate certificate, and subsequent independent experimentation. The primary stack is Python, PyTorch and Apple Metal Performance Shaders (MPS); complementary tools include MLX, MLX-LM, Ollama and llama.cpp. Maintain access to cloud NVIDIA CUDA for incompatible or demanding assignments.

Learning objectives include tensors, autograd, forward and backward propagation, loss functions, gradient descent, optimizers, regularization, validation, MLPs, CNNs, GANs, RNNs, LSTMs, attention and transformers. Secondary objectives include small open-weight language models, inference servers, quantization, LoRA, embeddings, RAG and AI agents.

## 2. Reference hardware and cost

| Component              | Specification                              |
|------------------------|--------------------------------------------|
| SoC                    | M4 Pro                                     |
| CPU                    | 14 cores (10 performance, 4 efficiency)    |
| GPU                    | 20 Apple GPU cores                         |
| Neural Engine          | 16 cores                                   |
| Unified memory         | 48 GB                                      |
| Rated memory bandwidth | 273 GB/s                                   |
| Internal SSD           | 1 TB                                       |
| Ethernet               | Gigabit                                    |
| Cooling                | Active                                     |
| OS                     | macOS                                      |
| Quoted price           | \$2,489.00 (user-supplied, not reverified) |

The CPU handles Python, preprocessing, tokenization, dataset loading and GPU orchestration. The GPU handles parallel tensor operations, convolutions, matrix multiplication and backpropagation. The Neural Engine is a separate accelerator used by technologies such as Core ML; ordinary PyTorch MPS training does not automatically use it. Unified memory cannot be upgraded later; storage can be supplemented with external Thunderbolt SSDs.

## 3. GPU core counts and performance

| Upgrade  | Core-count ratio | Increase |
|----------|-----------------:|---------:|
| 8 to 20  |            2.50x |     150% |
| 10 to 20 |            2.00x |     100% |
| 12 to 20 |            1.67x |    66.7% |
| 16 to 20 |            1.25x |      25% |

These are core-count ratios, not measured speedups. Actual throughput depends on operator implementation, batch size, utilization, memory bandwidth, precision, thermals and CPU/data-loading bottlenecks. For a purely hypothetical estimate, speedup = 1 + (20 / original cores - 1) × scaling efficiency. At 70% assumed efficiency, an 8-core workload taking 120 minutes would take about 59 minutes; this is not a benchmark.

| Chip               | Rated memory bandwidth |
|--------------------|-----------------------:|
| M4                 |               120 GB/s |
| M4 Pro             |               273 GB/s |
| M4 Max lower tier  |               410 GB/s |
| M4 Max higher tier |               546 GB/s |

M4 Pro has 2.275 times the rated bandwidth of M4. Memory-bound workloads, including low-batch autoregressive LLM decoding, can benefit from bandwidth, while compute-bound workloads may benefit from additional cores.

## 4. MPS versus CUDA

``` text
Python / PyTorch
  |-- mps  --> Metal / MPSGraph --> Apple GPU
  |-- cuda --> CUDA / cuDNN     --> NVIDIA GPU
  `-- cpu  --> CPU kernels
```

Apple GPU cores are not NVIDIA CUDA cores. CUDA does not execute natively on Apple GPUs. PyTorch’s high-level programming model is portable, but backend coverage is not identical.

| Capability                        | MPS                               | CUDA                   |
|-----------------------------------|-----------------------------------|------------------------|
| Tensors, autograd, CNNs           | Supported, operator-dependent     | Mature                 |
| GANs, LSTMs, transformers         | Supported for many configurations | Mature                 |
| FP64 GPU tensors                  | Unsupported                       | Hardware-dependent     |
| CUDA kernels, cuBLAS, cuDNN, NCCL | Unsupported                       | Supported              |
| Distributed GPU training          | Limited                           | Mature                 |
| Memory                            | Shared CPU/GPU pool               | Usually dedicated VRAM |

Apple has described its PyTorch MPS support as beta. Missing operators, numerical differences, mixed precision limitations, regressions and CUDA-specific dependencies remain possible. The exact current release status is not independently verified here. Use FP32 first, test the exact lab, and keep a CUDA fallback. Learning deep learning is not the same as learning CUDA programming.

## 5. CMU coursework alignment

The earlier discussion identified CMU’s AI Engineering Fundamentals Online Graduate Certificate and its Deep Learning component. Related CMU courses cover empirical risk minimization, backpropagation, SGD, momentum, regularizers, feedforward, convolutional and recurrent networks, and applications in vision, speech and translation. Related 11-785 coursework has included low-level implementation and practical assignments. These are not proof that the certificate uses identical labs.

| Workload                          | Expected suitability (not benchmarked) |
|-----------------------------------|----------------------------------------|
| NumPy, tensors, autograd, MLPs    | Excellent                              |
| MNIST, Fashion-MNIST, CIFAR CNNs  | Excellent                              |
| ResNet, autoencoders              | Good to excellent                      |
| Basic GAN/DCGAN, RNN/LSTM         | Good                                   |
| Small transformers and attention  | Good, operator-dependent               |
| Small open-weight model inference | Very good                              |
| CUDA-specific assignments         | Not supported locally                  |
| Large distributed training        | Poor fit                               |

Confirm the exact certificate syllabus, software versions, GPU requirements and grading environment before purchasing. Do not assume CMU officially supports MPS.

## 6. Unified memory and dataset size

A conventional workstation might have 64 GB system RAM and 16 GB dedicated GPU VRAM. These do not normally behave as one 80 GB GPU memory pool. Apple uses shared memory, but 48 GB unified memory is not 48 GB dedicated VRAM: macOS, applications, CPU tensors and GPU allocations compete for it. Transfers between PyTorch devices may still allocate or copy tensors.

A 100 GB dataset can reside on SSD while a DataLoader reads batches of 32, 64 or 128 samples. The entire dataset need not fit in RAM if the dataset implementation loads lazily. Preloading, caching, full-batch training and global preprocessing are exceptions. Larger datasets generally increase storage, I/O and time per epoch, not necessarily peak GPU memory.

``` text
SSD dataset -> Dataset / DataLoader -> CPU batch -> MPS tensors
 -> forward pass -> loss -> backward pass -> optimizer update -> next batch
```

| Dataset              |                       Samples | Approximate storage |
|----------------------|------------------------------:|---------------------|
| MNIST                |                        70,000 | 12 MB compressed    |
| Fashion-MNIST        |                        70,000 | 30 MB compressed    |
| CIFAR-10 / CIFAR-100 |                   60,000 each | 170 MB each         |
| Stanford Cars        |                        16,185 | ~2 GB               |
| ImageNet-1K          | ~1.28 million training images | ~150 GB             |

Sizes vary with packaging. Peak training memory includes model parameters, input batches, saved activations, gradients, optimizer state, temporary tensors, data-loader buffers, framework overhead and system memory.

For an RGB FP32 batch, input bytes = batch × 3 × height × width × 4. A batch of 64 images at 224×224 occupies 36.75 MiB; at 448×448 it occupies 147 MiB. A single FP32 feature map tensor of shape (64, 64, 224, 224) occupies 784 MiB. Multiple saved activations can dominate training memory.

For ordinary FP32 Adam, a useful lower-bound estimate is 16 bytes per trainable parameter: 4 for weights, 4 for gradients and 8 for two moment tensors. A 100M-parameter model therefore needs about 1.6 GB before activations and overhead. SGD, mixed precision and optimizer implementations change the estimate.

| Architecture  | Key memory and compute factors                         |
|---------------|--------------------------------------------------------|
| MLP           | Parameters and batch size                              |
| CNN           | Feature maps, image resolution, channels               |
| GAN           | Generator and discriminator, both optimizer states     |
| RNN/LSTM      | Sequence length, hidden states, recurrent dependencies |
| Transformer   | Parameters, context length, attention, activations     |
| LLM inference | Weights, KV cache, runtime buffers, bandwidth          |

Standard attention matrices can grow quadratically with sequence length; efficient implementations may avoid materializing them. Reduce batch size, resolution or sequence length if memory pressure is high; gradient accumulation and checkpointing may help where supported.

## 7. Native macOS development environment — setup

The following is added technical guidance. Commands are intended for a native ARM64 macOS terminal (zsh), not a Linux Docker container. They have not been executed on the target Mac. Use the course-required Python and PyTorch versions if specified. Python 3.12 is an illustrative starting point, subject to package compatibility.

### 7.1 Verify hardware and operating system

``` bash
uname -m                       # expected: arm64
sw_vers
system_profiler SPHardwareDataType SPDisplaysDataType
sysctl -n hw.memsize
xcode-select --install          # if command-line tools are not installed
```

Install native ARM64 Python from https://www.python.org/downloads/macos/ or use Homebrew (https://brew.sh/). If Homebrew is already installed:

``` bash
brew install python@3.12
python3.12 --version
```

Avoid running Python under Rosetta. Check the interpreter architecture after installation.

### 7.2 Create an isolated project environment

``` bash
mkdir -p ~/dev/deep-learning-lab
cd ~/dev/deep-learning-lab
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision
python -m pip install numpy pandas matplotlib scikit-learn jupyterlab ipykernel tensorboard
python -m pip check
python -m pip freeze > requirements-lock.txt
python -c 'import platform,sys; print(platform.machine(), sys.executable)'
```

The normal macOS PyTorch wheel includes MPS support when the build and OS support it. Do not install CUDA wheels or NVIDIA drivers on the Mac. No separate MPS pip package is needed. Consult https://pytorch.org/get-started/locally/ for the supported installation matrix. Install torchaudio only if required and use a version compatible with torch.

To recreate the environment on a comparable Mac:

``` bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
```

Do not assume a Mac lock file is portable to Linux CUDA; maintain platform-specific locks when necessary.

### 7.3 Verify MPS availability and actual execution

Save as `check_mps.py`:

``` python
import platform
import torch

print('Python architecture:', platform.machine())
print('PyTorch:', torch.__version__)
print('MPS built:', torch.backends.mps.is_built())
print('MPS available:', torch.backends.mps.is_available())
if not torch.backends.mps.is_available():
    raise RuntimeError('MPS unavailable: check OS, hardware and Python environment')

x = torch.randn(1024, 1024, device='mps', dtype=torch.float32,
                requires_grad=True)
y = (x @ x.T).mean()
y.backward()
torch.mps.synchronize()
print('Tensor device:', x.device)
print('Gradient device:', x.grad.device)
print('Loss:', y.item())
print('Allocated MiB:', torch.mps.current_allocated_memory() / 2**20)
```

``` bash
python check_mps.py
```

Expected: `MPS built: True`, `MPS available: True`, and tensor/gradient devices `mps:0` (or equivalent). Exact loss and allocation values vary. This tests forward computation and autograd, not merely backend detection.

### 7.4 Portable device selection

``` python
import torch

def select_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

device = select_device()
print(device)
```

Use `model.to(device)` before constructing the optimizer; move each input and label batch to the same device. Create new tensors on that device or use `zeros_like` and related functions. Do not hard-code `.cuda()` in portable labs.

## 8. JupyterLab and VS Code setup

Register the project environment as a notebook kernel:

``` bash
source ~/dev/deep-learning-lab/.venv/bin/activate
python -m ipykernel install --user --name dl-mps --display-name 'Python (Deep Learning MPS)'
jupyter kernelspec list
python -m jupyterlab
```

Open the local URL printed by JupyterLab. Create a Python notebook and select `Python (Deep Learning MPS)` from the kernel menu. Keep the server local; do not expose it publicly without authentication.

First notebook cell:

``` python
import sys, platform, torch
print(sys.executable)
print(platform.machine(), torch.__version__)
assert torch.backends.mps.is_available(), 'Wrong kernel or MPS unavailable'
device = torch.device('mps')
```

Second cell:

``` python
x = torch.randn(32, 3, 224, 224, device=device)
conv = torch.nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
y = conv(x)
print(x.shape, y.shape, y.device)
```

Expected shape: `(32, 16, 224, 224)`. The four arguments to `randn` here are batch size, channels, height and width (NCHW). `randn` creates normally distributed random values, not a dataset. `in_channels=3` means three input channels per image, not necessarily three tabular features.

Third cell:

``` python
loss = y.square().mean()
loss.backward()
torch.mps.synchronize()
print(conv.weight.grad.device)
```

In VS Code, install the Microsoft Python and Jupyter extensions. Open `~/dev/deep-learning-lab`, run **Python: Select Interpreter**, choose `.venv/bin/python`, then open an `.ipynb` file and select the registered kernel. For scripts, use the integrated terminal with the environment activated. Verify `sys.executable` in both environments. Restart the notebook kernel after package changes or when stale tensors retain memory. `%pip install package` installs into the active notebook environment; prefer reproducible terminal installs for course projects.

## 9. Complete CNN laboratory example

Save as `train_cnn.py`. This example downloads Fashion-MNIST (internet required), trains a small CNN and reports held-out test accuracy. It uses FP32 and `num_workers=0` for a straightforward macOS baseline. For hyperparameter tuning, create a separate validation split from training data and reserve the test set for final evaluation.

``` python
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def main():
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else
                          'mps' if torch.backends.mps.is_available() else 'cpu')
    print('Device:', device)
    transform = transforms.ToTensor()
    train = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
    test = datasets.FashionMNIST('data', train=False, download=True, transform=transform)
    train_loader = DataLoader(train, batch_size=64, shuffle=True, num_workers=0)
    test_loader = DataLoader(test, batch_size=128, shuffle=False, num_workers=0)
    model = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 7 * 7, 10)
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(3):
        model.train()
        total_loss = torch.zeros((), device=device)
        count = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * images.size(0)
            count += images.size(0)
        print(f'Epoch {epoch+1}: loss={total_loss.item()/count:.4f}')
    model.eval()
    correct = torch.zeros((), dtype=torch.int64, device=device)
    with torch.inference_mode():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(1) == labels).sum()
    print(f'Test accuracy: {correct.item()/len(test):.2%}')
    torch.save(model.state_dict(), 'fashion_cnn.pt')

if __name__ == '__main__':
    main()
```

``` bash
python train_cnn.py
```

For a notebook, paste the imports and function into one cell and call `main()` in another. `model.train()` enables training behavior; `model.eval()` changes dropout/batch-normalization behavior; `inference_mode()` disables gradient tracking for evaluation. The optimizer updates weights after `loss.backward()`. CrossEntropyLoss expects raw logits and integer class labels, not softmax probabilities.

Load a checkpoint portably with `torch.load('fashion_cnn.pt', map_location='cpu', weights_only=True)` and `model.load_state_dict(...)`, then move the model to the chosen device.

## 10. Benchmarking and memory monitoring

GPU operations can be asynchronous. Synchronize before and after timing. Compare identical models, inputs, precision, batch sizes and warmup conditions. The following measures matrix multiplication, not end-to-end training:

``` python
import time
import torch

def bench(device, n=2048, repeats=20):
    a = torch.randn(n, n, device=device)
    b = torch.randn(n, n, device=device)
    def sync():
        if device == 'mps': torch.mps.synchronize()
        elif device == 'cuda': torch.cuda.synchronize()
    for _ in range(5):
        c = a @ b
    sync()
    start = time.perf_counter()
    for _ in range(repeats):
        c = a @ b
    sync()
    return (time.perf_counter() - start) / repeats

print('CPU seconds:', bench('cpu'))
if torch.backends.mps.is_available():
    print('MPS seconds:', bench('mps'))
```

For meaningful lab benchmarks record samples/second, epoch time, batch size, model, OS and PyTorch version. In Activity Monitor use Window \> GPU History and the Memory tab (memory pressure and swap). GPU utilization is not proof that every operator runs on GPU.

``` python
if torch.backends.mps.is_available():
    torch.mps.synchronize()
    for label, value in [
        ('Tensor allocations', torch.mps.current_allocated_memory()),
        ('Driver allocations', torch.mps.driver_allocated_memory()),
        ('Recommended working set', torch.mps.recommended_max_memory())
    ]:
        print(f'{label}: {value / 2**30:.2f} GiB')
```

The recommended working set is not a guarantee of available physical memory. `torch.mps.empty_cache()` releases unused cached allocations, not live tensors. Delete unneeded references, avoid retaining computation graphs in metric lists, and restart notebooks when necessary. Do not disable allocator safety limits merely to force larger workloads.

## 11. Troubleshooting MPS

| Symptom                  | Action                                                            |
|--------------------------|-------------------------------------------------------------------|
| MPS not built            | Install supported native macOS PyTorch wheel                      |
| Built but unavailable    | Check macOS version, hardware, interpreter and wheel              |
| Notebook uses CPU        | Select correct kernel; inspect sys.executable and tensor.device   |
| Device mismatch          | Move model, inputs, labels and newly created tensors consistently |
| Float64 unsupported      | Convert floating NumPy data to float32; preserve integer labels   |
| Unsupported operator     | Check upstream issue; try supported alternative or CPU fallback   |
| Out of memory            | Reduce batch/resolution/context, close apps, release live tensors |
| Slow training            | Warm up, synchronize timing, profile CPU loading and GPU work     |
| DataLoader worker errors | Start with num_workers=0; use main guard for scripts              |
| CUDA-only extension      | Run on NVIDIA cloud environment                                   |

Enable CPU fallback for eligible unsupported operations before launching Python or Jupyter:

``` bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python train_cnn.py
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m jupyterlab
```

Restart the notebook kernel/server as appropriate. Fallback may slow training and does not fix every unsupported operation. Disable it for strict compatibility testing. Avoid frequent `.item()` or `.cpu()` calls inside tight training loops because they can synchronize GPU work. Start with FP32; test autocast and reduced precision only when supported by the installed version and model. Conventional Linux Docker containers on macOS do not normally expose MPS; run native Python for GPU work.

## 12. Complementary MLX and local language models

MLX is optimized for Apple Silicon and unified memory. Keep PyTorch as the primary course framework; use MLX-LM for compatible open-weight model inference, quantization and fine-tuning. Other options are Ollama and llama.cpp with Metal acceleration.

Example separate environment:

``` bash
python3.12 -m venv ~/dev/mlx-env
source ~/dev/mlx-env/bin/activate
python -m pip install --upgrade pip mlx-lm
mlx_lm.generate --help
# Example model identifier; verify availability and license before downloading:
mlx_lm.generate --model mlx-community/Qwen2.5-1.5B-Instruct-4bit --prompt 'Explain backpropagation.'
```

Model families include Phi, Gemma, Llama, Qwen, Mistral, DeepSeek and SmolLM. Verify each model’s license, architecture and backend support. Model downloads require network access and storage.

| Parameters |   FP32 | FP16/BF16 |  INT8 |   INT4 |
|-----------:|-------:|----------:|------:|-------:|
|         1B |   4 GB |      2 GB |  1 GB | 0.5 GB |
|         3B |  12 GB |      6 GB |  3 GB | 1.5 GB |
|         7B |  28 GB |     14 GB |  7 GB | 3.5 GB |
|         8B |  32 GB |     16 GB |  8 GB |   4 GB |
|        14B |  56 GB |     28 GB | 14 GB |   7 GB |
|        32B | 128 GB |     64 GB | 32 GB |  16 GB |
|        70B | 280 GB |    140 GB | 70 GB |  35 GB |

These are raw decimal GB estimates: parameters × bits / 8. Actual formats include metadata, mixed precision, KV cache and runtime buffers. On 48 GB, 1–8B models are attractive, 9–14B generally practical when quantized, 20–32B potentially practical with suitable quantization, and 70B marginal rather than a target. Context length and concurrent requests matter. For an illustrative budget, reserve 10 GB for system/runtime: a raw 32B INT4 model leaves 22 GB, while a raw 70B INT4 model leaves only 3 GB. Neither calculation guarantees fit.

Inference is not full training. LoRA freezes base weights and trains a smaller set of adapter parameters, reducing optimizer/gradient memory. Full FP32 Adam training requires roughly 1.6 GB for 100M parameters, 8 GB for 500M, 16 GB for 1B, 48 GB for 3B and 112 GB for 7B, before activations. This Mac is not a large foundation-model pretraining system.

For a local inference server, install Ollama from https://ollama.com/ and start the application (or `ollama serve` if no server is running). Example, subject to model availability:

``` bash
ollama pull qwen2.5:1.5b
ollama run qwen2.5:1.5b
curl http://localhost:11434/api/generate -d '{"model":"qwen2.5:1.5b","prompt":"Explain CNNs","stream":false}'
```

Keep the service bound to localhost unless you deliberately configure secure network access. Gigabit Ethernet is adequate for typical local text inference requests; large dataset transfers or NAS may benefit from faster networking.

## 13. Storage and hardware alternatives

Illustrative 1 TB allocation: 100 GB OS/apps, 80 GB development environments, 250 GB datasets, 200 GB models, 150 GB checkpoints/experiments, 220 GB free. Actual usage varies; preserve free space for updates and temporary files. External SSDs and backups are advisable.

| Configuration             | Assessment                           |
|---------------------------|--------------------------------------|
| M4 8–10 GPU / 16 GB       | Entry-level; limited future headroom |
| M4 10 GPU / 24–32 GB      | Adequate to capable for labs         |
| M4 Pro 16 GPU / 24 GB     | Compute-oriented                     |
| M4 Pro 16 GPU / 48 GB     | Balanced                             |
| M4 Pro 20 GPU / 48 GB     | Preferred reference configuration    |
| M4 Pro 20 GPU / 64 GB     | More model headroom                  |
| M4 Max 32–40 GPU / 64 GB+ | Higher-end, other Mac models         |

Verify actual available configurations. At \$2,489 compare a similarly priced NVIDIA workstation: CUDA has stronger ecosystem coverage, discrete VRAM may constrain model size, desktop GPUs/RAM may be upgradeable, and power/size vary. Apple offers shared memory, compact size and energy efficiency. No specific competing workstation or measured price/performance comparison was established in the preceding discussion.

## 14. Hybrid local/cloud CUDA strategy

Use native MPS for daily development, Git for version control, and Azure ML, Colab or Kaggle for CUDA-only labs or larger experiments. On the cloud machine install the CUDA-enabled PyTorch build recommended for its environment, verify `torch.cuda.is_available()`, and use the portable device selection function. Keep data and checkpoints portable and avoid committing secrets or large datasets to Git. Azure GPU quotas, regional capacity and costs must be checked; stop/delete compute when finished as appropriate. Cloud access is a contingency, not a guarantee of capacity.

## 15. Learning roadmap and purchase checklist

Progress from Python/NumPy and mathematical foundations to tensors/autograd, training loops and validation, CNNs/GANs/RNNs/LSTMs, attention/transformers, then open-weight models, LoRA, local servers and hybrid cloud experimentation.

- [ ] Confirm exact CMU syllabus and required GPU/backend.
- [ ] Confirm Python/PyTorch versions and MPS operator compatibility.
- [ ] Verify CUDA fallback access and budget.
- [ ] Compare 48 GB versus 64 GB and a similarly priced NVIDIA system.
- [ ] Review workload-specific benchmarks rather than core-count ratios.
- [ ] Confirm quoted price and configuration.
- [ ] Plan external storage and backup.
- [ ] Run MPS smoke test, notebook test and representative CNN lab.

## 16. Documentation and resources

- Apple Mac mini specifications: https://www.apple.com/mac-mini/specs/
- Apple accelerated PyTorch: https://developer.apple.com/metal/pytorch/
- Metal: https://developer.apple.com/metal/
- PyTorch installation: https://pytorch.org/get-started/locally/
- MPS backend: https://docs.pytorch.org/docs/stable/notes/mps.html
- MPS APIs: https://docs.pytorch.org/docs/stable/mps.html
- MPS environment variables: https://docs.pytorch.org/docs/stable/mps_environment_variables.html
- DataLoader: https://docs.pytorch.org/docs/stable/data.html
- PyTorch tutorials: https://docs.pytorch.org/tutorials/
- JupyterLab: https://jupyterlab.readthedocs.io/en/stable/getting_started/installation.html
- VS Code Python: https://code.visualstudio.com/docs/languages/python
- MLX: https://github.com/ml-explore/mlx
- MLX-LM: https://github.com/ml-explore/mlx-lm
- Hugging Face: https://huggingface.co/docs
- Ollama: https://ollama.com/
- llama.cpp: https://github.com/ggml-org/llama.cpp
- CMU certificate: https://www.cmu.edu/online/ai-engineering-fundamentals
- CMU related deep learning curriculum: https://deeplearning.cs.cmu.edu/
- Azure ML: https://learn.microsoft.com/en-us/azure/machine-learning/
- CUDA: https://docs.nvidia.com/cuda/

## 17. Conclusion and scope

The 20-core M4 Pro, 48 GB unified memory and 273 GB/s rated bandwidth form a compelling Apple-based learning workstation, with cloud CUDA as a fallback. The memory capacity is justified by training working sets and future model experimentation, not by an assumption that every dataset must fit in RAM. The 16-core Neural Engine is not the normal PyTorch MPS training accelerator.

This guide consolidates the preceding overview into portable Markdown, replacing interactive diagrams, sliders and images with static tables, formulas and text diagrams, and expands the practical setup. It is not a verbatim export of the interactive response. The price, current MPS release status, exact CMU requirements, external links and model identifiers have not been independently reverified; example programs have not been run on Apple hardware. Treat compatibility and performance assessments as engineering expectations, not measured results.

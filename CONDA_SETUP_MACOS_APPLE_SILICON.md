# Consolidated Conda Setup Commands — macOS / Apple Silicon

## 1. Confirm the user and Conda installation

```bash
whoami
echo "$HOME"
conda --version
conda info
conda config --show-sources
```

These are diagnostic rather than configuration commands, but they are useful on a new machine.

## 2. Check ownership of the user Conda directory

```bash
ls -ld ~/.conda
ls -la ~/.conda
```

If `~/.conda` is incorrectly owned by `root`, repair it with:

```bash
sudo chown -R "$USER":"$(id -gn)" ~/.conda
```

Then verify:

```bash
ls -ld ~/.conda
find ~/.conda ! -user "$USER" -ls
```

The `find` command should ideally return **no output**.

> The `chown` command is a repair command, not something that needs to be run routinely.

## 3. Create user-owned Conda storage directories

```bash
mkdir -p ~/.conda/envs
mkdir -p ~/.conda/pkgs
```

Verify:

```bash
ls -ld ~/.conda/envs
ls -ld ~/.conda/pkgs
```

## 4. Configure Conda to use them

```bash
conda config --add envs_dirs ~/.conda/envs
conda config --add pkgs_dirs ~/.conda/pkgs
```

Then verify the effective configuration:

```bash
conda config --show envs_dirs
conda config --show pkgs_dirs
conda config --show-sources
conda info
```

The important results should resemble:

```text
package cache:
    /Users/<username>/.conda/pkgs

envs directories:
    /Users/<username>/.conda/envs
    /opt/homebrew/anaconda3/envs
```

Do **not** repeatedly run the two `conda config --add` commands after initial setup.

## 5. Trigger/verify Anaconda Terms of Service

```bash
conda search python
```

If prompted, accept the appropriate Anaconda Terms of Service.

Then verify:

```bash
ls -ld ~/.conda/tos
ls -la ~/.conda/tos
```

Use `~/.conda/tos`, not `./conda/tos`; the latter is relative to the current directory.

## 6. Create the Apple Silicon ML environment

From the repository containing the YAML:

```bash
conda env create -f ./CONDA_ENV_TORCH_VISION_AUDIO-PYTHON3.11-MAC-ARM64.YML
```

Do not use the Windows-specific environment YAML for this macOS setup.

## 7. Activate and inspect the environment

```bash
conda activate testdrive-dl-mm
echo "$CONDA_PREFIX"
conda env list
```

Expected prefix:

```text
/Users/<username>/.conda/envs/testdrive-dl-mm
```

## 8. Verify Python and architecture

```bash
python -c "import sys, platform; print('Python:', sys.version); print('Executable:', sys.executable); print('Machine:', platform.machine())"
```

Expected architecture:

```text
arm64
```

## 9. Verify the major ML frameworks

### PyTorch

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('MPS available:', torch.backends.mps.is_available())"
```

### TensorFlow

```bash
python -c "import tensorflow as tf; print('TensorFlow:', tf.__version__); print('Devices:', tf.config.list_physical_devices())"
```

### Scientific Python stack

```bash
python -c "import numpy, scipy, pandas, sklearn; print('NumPy:', numpy.__version__); print('SciPy:', scipy.__version__); print('Pandas:', pandas.__version__); print('scikit-learn:', sklearn.__version__)"
```

## Commands not to carry forward

Do not use the Windows-specific environment file on the Mac:

```bash
conda env create -f ./CONDA_ENV_TORCH_VISION_AUDIO-PYTHON3.11.YML
```

Broad recursive permission changes were not required:

```bash
chmod -R ...
```

Also avoid:

```bash
sudo conda ...
sudo pip ...
sudo python ...
```

The ownership repair command belongs in troubleshooting rather than the routine installation path.

## Essential rebuild sequence

```bash
# Create user-owned Conda directories
mkdir -p ~/.conda/envs
mkdir -p ~/.conda/pkgs

# Configure Conda
conda config --add envs_dirs ~/.conda/envs
conda config --add pkgs_dirs ~/.conda/pkgs

# Verify configuration
conda config --show envs_dirs
conda config --show pkgs_dirs
conda info

# Accept/verify Anaconda ToS if necessary
conda search python

# Create ML environment
conda env create \
  -f ./CONDA_ENV_TORCH_VISION_AUDIO-PYTHON3.11-MAC-ARM64.YML

# Activate
conda activate testdrive-dl-mm

# Verify environment location
echo "$CONDA_PREFIX"

# Verify architecture/Python
python -c "import sys, platform; print(sys.version); print(sys.executable); print(platform.machine())"

# Verify PyTorch / Apple Metal
python -c "import torch; print(torch.__version__); print('MPS:', torch.backends.mps.is_available())"

# Verify TensorFlow
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices())"
```

### Permission troubleshooting

If `~/.conda` is owned by `root`:

```bash
sudo chown -R "$USER":"$(id -gn)" ~/.conda
```

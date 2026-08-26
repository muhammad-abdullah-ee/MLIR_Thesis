# Environment Setup from Scratch

This document describes how to set up the LLVM / MLIR / torch-mlir build
environment on a fresh Ubuntu 24.04+ machine, starting from nothing.

**Disk and time estimates:**

| Path | Build time (12-core) | Disk space |
|------|----------------------|------------|
| MLIR-only (Path A) | ~45 min | ~15 GB |
| Full torch-mlir (Path B) | ~3–5 hours | ~130 GB |

Path A is enough for `learn-mlir-pass`.
Path B is required for the `quant-tutorial` Python scripts (torch-mlir Python
bindings + PyTorch).

---

## 0. System packages

```bash
sudo apt-get update
sudo apt-get install -y \
    git \
    build-essential \
    clang lld \
    python3 python3-venv python3-pip \
    libz-dev zlib1g-dev
```

Clang + LLD are strongly recommended over GCC for building LLVM — they reduce
build time and peak RAM usage.

---

## 1. Clone torch-mlir (includes LLVM as a submodule)

torch-mlir bundles the exact LLVM commit it was tested against under
`externals/llvm-project`.  Cloning torch-mlir and initialising submodules
gives you both.

```bash
cd ~/Thesis          # or wherever you keep projects
git clone https://github.com/llvm/torch-mlir.git
cd torch-mlir

# Pull LLVM and StableHLO submodules (llvm-project is ~2.6 GB)
git submodule update --init --recursive externals/llvm-project
git submodule update --init --recursive externals/stablehlo
```

---

## 2. Python virtual environment

cmake and ninja are installed **inside the venv** — not from apt — so that the
versions match what torch-mlir was tested with.

```bash
cd ~/Thesis
python3 -m venv mlir_venv
source mlir_venv/bin/activate

# Install build tools into the venv
pip install cmake ninja wheel setuptools packaging pyyaml
```

Add the following line to your `~/.bashrc` (or re-run it each session):

```bash
source ~/Thesis/mlir_venv/bin/activate
```

Verify versions:

```bash
cmake --version    # expect 3.x
ninja --version    # expect 1.x
```

---

## Path A — MLIR-only build

This produces the MLIR tools and CMake packages that `learn-mlir-pass` needs.
It does **not** build the torch-mlir Python bindings or PyTorch integration.

```bash
cd ~/Thesis/torch-mlir

cmake -GNinja -B build externals/llvm-project/llvm \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DLLVM_ENABLE_PROJECTS=mlir \
  -DLLVM_TARGETS_TO_BUILD=host \
  -DLLVM_ENABLE_ASSERTIONS=OFF \
  -DLLVM_PARALLEL_LINK_JOBS=2

cmake --build build -- -j$(nproc)
```

**Flag notes:**

| Flag | Why |
|------|-----|
| `-DLLVM_ENABLE_PROJECTS=mlir` | Build only MLIR (skips clang, lldb, etc.) |
| `-DLLVM_TARGETS_TO_BUILD=host` | Compile for your machine's architecture only |
| `-DLLVM_ENABLE_ASSERTIONS=OFF` | Release mode; turn ON if you want crash messages during development |
| `-DLLVM_PARALLEL_LINK_JOBS=2` | Linker is RAM-heavy; limit to avoid OOM on machines with < 32 GB RAM |
| `clang` / `lld` (implicit) | Faster than GCC for this codebase |

After the build, the paths used by `learn-mlir-pass` are:
```
build/lib/cmake/mlir    →  MLIR_DIR
build/lib/cmake/llvm    →  LLVM_DIR
build/bin/mlir-opt      →  the standard MLIR optimizer binary
build/bin/mlir-tblgen   →  tablegen code generator
```

---

## Path B — Full torch-mlir build

Required if you also want the Python bindings (`from torch_mlir.fx import ...`).

```bash
cd ~/Thesis/torch-mlir

# Install Python dependencies for the binding build
pip install -r build-requirements.txt
pip install --extra-index-url https://download.pytorch.org/whl/cpu \
    -r pytorch-requirements.txt

cmake -GNinja -B build externals/llvm-project/llvm \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DLLVM_ENABLE_PROJECTS=mlir \
  -DLLVM_EXTERNAL_PROJECTS=torch-mlir \
  -DLLVM_EXTERNAL_TORCH_MLIR_SOURCE_DIR="$PWD" \
  -DMLIR_ENABLE_BINDINGS_PYTHON=ON \
  -DLLVM_TARGETS_TO_BUILD=host \
  -DLLVM_ENABLE_ASSERTIONS=OFF \
  -DLLVM_PARALLEL_LINK_JOBS=2

cmake --build build -- -j$(nproc)
```

After the build, set up the Python path for `torch_mlir`:

```bash
# Add to ~/.bashrc or source before running Python scripts
source ~/Thesis/torch-mlir/setup_env.sh
```

---

## 3. Build `learn-mlir-pass`

Once either Path A or Path B is complete, `learn-mlir-pass` builds against the
same `build/` directory.

```bash
cd ~/Thesis/learn-mlir-pass

cmake -B build -S . \
  -DMLIR_DIR=~/Thesis/torch-mlir/build/lib/cmake/mlir \
  -DLLVM_DIR=~/Thesis/torch-mlir/build/lib/cmake/llvm \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build
```

Verify:

```bash
./build/tools/learn-opt --help | grep -E "Available Dialects|lower-calc"
# Should show: arith, builtin, calc, func
# Should show: --lower-calc-to-arith
```

---

## 4. Re-entering the environment after a reboot

Each new terminal session needs:

```bash
source ~/Thesis/mlir_venv/bin/activate          # cmake, ninja, pip
# If you need Python torch-mlir bindings:
source ~/Thesis/torch-mlir/setup_env.sh
```

---

## Troubleshooting

**Out of memory during link**
Reduce `LLVM_PARALLEL_LINK_JOBS` to `1`. Each linker process can peak at
8–12 GB RAM.

**`mlir-tblgen: command not found`**
The build did not finish, or `build/bin` is not in `$PATH`.
Run `cmake --build build` again and check for errors.

**`No rule to make target` after adding a new `.cpp` file**
You added a file to CMakeLists.txt but did not re-run CMake.
Run `cmake -B build -S .` (same command as the configure step) then rebuild.

**`cmake` not found outside the venv**
`cmake` is installed inside `mlir_venv`, not system-wide.
Always `source mlir_venv/bin/activate` first.

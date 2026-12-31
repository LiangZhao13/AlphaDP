# Installation

AlphaDP requires **Python 3.10+** and uses standard scientific Python packages (`numpy`, `scipy`, `pandas`, `matplotlib`, `gymnasium`, `torch`).

## Standard Install

Clone the repository and install AlphaDP in editable mode:

```bash
git clone https://github.com/LiangZhao13/AlphaDP.git
cd AlphaDP
pip install -e .
```

If you want to install a specific branch (for example, the decoupled MSS OSV branch with retrained pretrained checkpoints):

```bash
git clone -b feat/mss-osv-decoupled-retrained --single-branch https://github.com/LiangZhao13/AlphaDP.git
cd AlphaDP
pip install -e .
```

## Optional Dependency Groups

=== "Development & Notebooks"

    Includes `pytest`, `jupyter`, `nbformat`, `nbconvert`, and `ipykernel`:

    ```bash
    pip install -e ".[dev]"
    ```

=== "Documentation Site"

    Includes `mkdocs`, `mkdocs-material`, and `pymdown-extensions`:

    ```bash
    pip install -e ".[docs]"
    ```

=== "Both"

    ```bash
    pip install -e ".[dev,docs]"
    ```

## PyTorch (CPU vs. CUDA)

The base dependency specifies `torch>=2.0`. By default, `pip` installs the standard PyTorch wheel for your platform. For GPU training on Linux/Windows, install the CUDA-enabled build matching your driver from the official PyTorch index before running `pip install -e .`.

## Verify Installation

Run the full unit test suite (single-threaded BLAS avoids oversubscription on multi-core CPUs):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -v
```

## Local Documentation Preview

To preview this documentation site locally with live reload:

```bash
mkdocs serve
```

Then open `http://127.0.0.1:8000` in your browser. To verify the static build with strict link and configuration checks:

```bash
mkdocs build --strict
```

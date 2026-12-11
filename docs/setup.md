# Environment and model setup

Run commands from the project root. Use a separate environment for upstream training tools if needed. The planner and synthetic tests need only Python 3.10+ and NumPy. The simulator layer adds Meta-World, Gymnasium and MuJoCo.

```bash
python -m venv .venv
# Linux
source .venv/bin/activate
# Windows PowerShell instead
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-sim.txt
python -m src.experiments run primary-single --seed 0 --output runs/single-check.jsonl
```

For the real renderer regression test set `TEST_METAWORLD=1` in the shell before running the tests. On headless Linux, select a working MuJoCo rendering backend such as EGL. The Windows test environment used Meta-World 3.0.0, Gymnasium 1.2.1 and MuJoCo 3.8.0. MuJoCo 3.17.0 failed during Meta-World weld initialization.

## Frozen inference

Install a matching [PyTorch and torchvision build](https://pytorch.org/get-started/locally/) for the GPU first. The following commands use the [official JEPA-WMs source](https://github.com/facebookresearch/jepa-wms/tree/13cf1d9c7e476f53c17714d2e0f1dc239a883ce0) and [Meta-World checkpoint](https://huggingface.co/facebook/jepa-wms/blob/main/jepa_wm_metaworld.pth.tar). The loader verifies the Git revision and SHA-256 before loading weights. It uses the release's inference code directly from the checkout.

```bash
python -m pip install -r requirements-jepa.txt
git clone https://github.com/facebookresearch/jepa-wms.git vendor/jepa-wms
git -C vendor/jepa-wms checkout 13cf1d9c7e476f53c17714d2e0f1dc239a883ce0
python -c "from pathlib import Path; Path('checkpoints').mkdir(exist_ok=True)"
curl -fL https://huggingface.co/facebook/jepa-wms/resolve/main/jepa_wm_metaworld.pth.tar -o checkpoints/jepa_wm_metaworld.pth.tar
```

The expected checkpoint digest is `c3297772c7af4e84c28bd0c0937e22398a888848305014bb3ab3f1508a310bd8`. The released encoder loads DINOv2 ViT-S/14 through Torch Hub. Prepare this cache on a networked machine before using an offline node. To reproduce the local encoder cache, run the following in Bash with an empty cache directory.

```bash
export TORCH_HOME="$PWD/vendor/torch"
mkdir -p "$TORCH_HOME/hub/checkpoints"
git clone https://github.com/facebookresearch/dinov2.git "$TORCH_HOME/hub/facebookresearch_dinov2_main"
git -C "$TORCH_HOME/hub/facebookresearch_dinov2_main" checkout 7764ea0f912e53c92e82eb78a2a1631e92725fc8
curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth -o "$TORCH_HOME/hub/checkpoints/dinov2_vits14_pretrain.pth"
```

The local DINOv2 weights had SHA-256 `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`. On PowerShell set `$env:TORCH_HOME="$PWD/vendor/torch"` and `$env:PYTHONUTF8="1"` when using the local cache. Keep both source trees, weights, datasets and videos outside tracked files.

```bash
python -m src.experiments run primary-jepa --seed 0 --upstream vendor/jepa-wms --checkpoint checkpoints/jepa_wm_metaworld.pth.tar --output runs/jepa-check.jsonl
```

## Member 1 reproduction record

Record the upstream evaluation command, package lock, hardware, checkpoint hashes, seed, success definition, camera convention and log location. Confirm nonblank RGB, identical expert and agent initial states, 4-D bounds, finite scores, and the meaning of the distance field. Check the secondary task separately. Document any difference from the upstream protocol before releasing jobs to Member 3.

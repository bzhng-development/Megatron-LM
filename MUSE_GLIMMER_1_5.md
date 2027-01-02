# Muse Glimmer 1.5 BF16 checkpoint conversion in Megatron-LM

This port is based on `c9d541078`. The [Miles recipe](https://github.com/bzhng-development/miles/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md) uses [Megatron-Bridge](https://github.com/bzhng-development/Megatron-Bridge/tree/glimmer/zero-kl-work). No Miles replay has been attributed to this port.

## Changes

| Component | Before | This branch |
| --- | --- | --- |
| Final RMSNorm gain | Stored as `gain - 1` and restored in BF16, which changed 1,163 of 6,656 values | Stored as is. The decoder block norms stay zero-centered |
| Query scale | Folded into the attention softmax scale | Multiplied into the query after QK RMSNorm and before RoPE. In batch-invariant mode, Miles folds it back into the softmax scale to match SGLang |
| Logit scale and soft cap | Model dtype (BF16) | FP32 |
| Vision patch order (`use_ij_pos_encoding`) | Ignored on import and dropped on export | Kept in both directions |

The first three rows apply to Glimmer 1.5 checkpoints with `use_ij_pos_encoding=true`. Missing or false flags retain the older decoder arithmetic. The patch-order flag is preserved on import and export when present. NVFP4 and MXFP8 conversion happens in the trainer and server.

## Pinned environment

Use a fresh writable `/repro` shared by both image steps below. The recorded setup used Python 3.12 and one B300 on one host. Build Transformer Engine once in `lmsysorg/sglang-nightly:nightly-dev-20261231-53c6433b` (digest `sha256:2ff0c969ca34577928e75e619ce97f2401ce2e5afe9620e487d8989375a6d785`). Skip this step if the same `te` directory was prepared by the [SGLang recipe](https://github.com/bzhng-development/sglang/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md).

```bash te
set -euo pipefail
export REPRO=${REPRO:-/repro}
export P=/opt/sglang/bin/python3
mkdir -p "$REPRO"
export CUDNN_PATH=/opt/sglang/lib/python3.12/site-packages/nvidia/cudnn
export CPLUS_INCLUDE_PATH="$CUDNN_PATH/include:/opt/sglang/lib/python3.12/site-packages/nvidia/nccl/include"
NVTE_FRAMEWORK=pytorch NVTE_CUDA_ARCHS=103 CUDA_HOME=/usr/local/cuda MAX_JOBS=8 NVTE_BUILD_MAX_JOBS=8 \
  uv pip install --python "$P" --target "$REPRO/te" --no-deps --no-build-isolation \
  transformer-engine==2.22.0 transformer-engine-cu13==2.22.0 transformer-engine-torch==2.22.0
```

Run the remaining commands in `radixark/miles:dev-202612311231` (digest `sha256:c6039da3211f20743ac41834b31a2b37050011749c0076daaf46acc6dc37e828`). The module search order matters. Both the Transformers and Transformer Engine directories must come before the packages in the image.

```bash setup
set -euo pipefail
export REPRO=${REPRO:-/repro}
export P=/opt/sglang/bin/python3
mkdir -p "$REPRO"
git clone --filter=blob:none --no-checkout https://github.com/bzhng-development/Megatron-LM.git "$REPRO/megatron"
git -C "$REPRO/megatron" checkout --detach a6fa90ec2d3f9f9c7fd6dc6ffde5ffae7f062e05
uv pip install --python "$P" --target "$REPRO/deps" --no-deps transformers==5.23.0
```

## Tests

```bash test
set -euo pipefail
cd "$REPRO/megatron"
PYTHONPATH="$REPRO/deps:$REPRO/te:$PWD" "$P" -m pytest -q -p no:cacheprovider \
  tests/unit_tests/bridge/muse_glimmer/test_muse_glimmer.py \
  tests/unit_tests/determinism/kernels/test_muse_glimmer_vision.py
```

Job 10609 passed all 35 tests in this suite on one B300.

## Check the real final gain

Set `MODEL` to a read-only local copy of `meta-models/Muse-Glimmer-1.5-30B` at revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`. This check on one CPU rank reads the final gain tensor and the release metadata. It checks the SHA-256 digests of the config, index and gain, then calls this checkout's import and export mappings. All checks run with Python optimization enabled or disabled. With the release's `use_ij_pos_encoding=true`, all 6,656 BF16 elements matched. With the legacy mapping, 1,163 elements changed after subtracting and adding 1 in BF16. The check covers one tensor. It does not certify every tensor in a full checkpoint round trip.

```bash gain
set -euo pipefail
cd "$REPRO/megatron"
PYTHONPATH="$REPRO/deps:$REPRO/te:$PWD" "$P" - megatron "${MODEL:?Set MODEL to the local BF16 snapshot}" <<'PY'
"""Check the real BF16 final gain against both available bridge mappings on one CPU rank."""

import hashlib
import json
from pathlib import Path
import sys
import os
from types import SimpleNamespace
import torch
from safetensors import safe_open

from megatron.bridge.models.muse.muse_glimmer.muse_glimmer_bridge import (
    MuseGlimmerBridge,
)
import inspect

expected = (
    Path(os.environ["REPRO"])
    / ("bridge/src" if sys.argv[1] == "bridge" else "megatron")
).resolve()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pinned(cls):
    actual = Path(inspect.getfile(cls)).resolve()
    require(actual.is_relative_to(expected), f"unexpected source {actual}")
    print("SOURCE", cls.__name__, actual, hashlib.sha256(actual.read_bytes()).hexdigest())


def metadata(filename, sha):
    raw = (root / filename).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == sha, f"wrong file {filename}")
    return json.loads(raw)


pinned(MuseGlimmerBridge)
root = Path(sys.argv[2])
hf = metadata("config.json", "31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e")
require(hf["vision_config"]["use_ij_pos_encoding"] is True, "unexpected model version")
name = "model.language_model.norm.weight"
index = metadata(
    "model.safetensors.index.json", "4f2dfe74a36e18dc6ce8f2a45e9c44eb4bd513d689a37c0c17c0385add651780"
)["weight_map"]
require(
    len(index) == 1436
    and not any(".mlp." in k and k.endswith(".bias") and "language_model" in k for k in index),
    "unexpected model keys",
)
with safe_open(root / index[name], framework="pt", device="cpu") as src:
    gain = src.get_tensor(name).clone()


def bits(x, stage):
    require(x.shape == (6656,) and x.dtype == torch.bfloat16, f"invalid {stage} shape or dtype")
    return x.view(torch.int16).clone()


reference = bits(gain, "input")
digest = hashlib.sha256(reference.numpy().tobytes()).hexdigest()
require(digest == "b64b5485bc76e0090ddf08494e9c5400ca98f66286b4d2711480943876415ccd", "wrong gain")
old = ((gain - 1) + 1).view(torch.int16)
lost = (old != reference).sum().item()
require(lost == 1163, "unexpected legacy rounding")
print("REFERENCE", root.name, name, digest, len(index), "bias-free language MLP", lost, flush=True)
for flag in (True, False, None):
    bridge = MuseGlimmerBridge()
    bridge.hf_config = SimpleNamespace(vision_config=SimpleNamespace(use_ij_pos_encoding=flag))
    mapping = bridge.mapping_registry().megatron_to_hf_lookup("decoder.final_norm.weight")
    pinned(type(mapping))
    layer = torch.nn.RMSNorm(len(gain), dtype=torch.bfloat16)
    loaded = mapping.hf_to_megatron(gain.clone(), layer)
    saved = bits(loaded, "import")
    require(torch.equal(saved, reference if flag else (gain - 1).view(torch.int16)), "wrong imported gain")
    exported = mapping.megatron_to_hf(loaded.clone(), layer)
    require(list(exported) == [name], "wrong exported key")
    result = bits(exported[name], "export")
    require(torch.equal(result, reference if flag else old), "wrong exported gain")
    print("MAPPED", sys.argv[1], flag, type(mapping).__name__, (result != reference).sum().item(), flush=True)


PY
```

The unit tests cover text and still images. Video and multi-host behavior remain unverified.

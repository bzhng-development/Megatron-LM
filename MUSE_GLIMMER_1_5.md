# Muse Glimmer 1.5 on Megatron-LM: BF16 checkpoint conversion

One commit on top of Megatron-LM `c9d541078`: lossless BF16 import and export of `meta-models/Muse-Glimmer-1.5-30B`, and a forward that follows the checkpoint's arithmetic. There is no PR for this work.

These are the fixes from the [Megatron-Bridge branch](https://github.com/bzhng-development/Megatron-Bridge/tree/glimmer/zero-kl-work), ported to the new home of the archived Bridge code. Miles stays on the Bridge branch until it moves to a newer Megatron-LM.

## Changes

| Component | Before | This branch |
| --- | --- | --- |
| Final RMSNorm gain | Stored as `gain - 1` and restored in BF16, which changed 1,163 of 6,656 values | Stored as is. The decoder block norms stay zero-centered |
| Query scale | Folded into the attention softmax scale | Multiplied into the query after QK RMSNorm and before RoPE |
| Logit scale and soft cap | Model dtype (BF16) | FP32 |
| Vision patch order (`use_ij_pos_encoding`) | Ignored on import and dropped on export | Kept in both directions |

The first three apply only to checkpoints with `use_ij_pos_encoding: true`, as in Glimmer 1.5. Older Glimmer checkpoints keep the previous path.

## Environment and tests

Run on a B300 in `radixark/miles:dev-202612311231` (`sha256:c6039da3211f20743ac41834b31a2b37050011749c0076daaf46acc6dc37e828`):

```bash test
git clone --filter=blob:none --no-checkout https://github.com/bzhng-development/Megatron-LM.git
cd Megatron-LM
git checkout --detach a6fa90ec2d3f9f9c7fd6dc6ffde5ffae7f062e05
PYTHONPATH="$PWD" /opt/sglang/bin/python3 -m pytest -q \
  tests/unit_tests/bridge/muse_glimmer/test_muse_glimmer.py \
  tests/unit_tests/determinism/kernels/test_muse_glimmer_vision.py
```

All 35 tests pass on B300. A separate round trip of the real checkpoint kept all 6,656 final RMSNorm gains bit-identical.

## Limits

- The zero-KL results in the [Miles branch](https://github.com/bzhng-development/miles/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md) use the Bridge branch. Miles on this branch is untested.
- Text and still images only. Video inputs are untested.

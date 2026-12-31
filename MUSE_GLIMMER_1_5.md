# Muse Glimmer 1.5 in Megatron-LM

This branch is one commit on top of Megatron-LM `c9d541078`. It fixes BF16 checkpoint conversion and decoder arithmetic for `meta-models/Muse-Glimmer-1.5-30B`. There is no PR open from this branch.

These are the fixes from the [Megatron-Bridge branch](https://github.com/bzhng-development/Megatron-Bridge/tree/glimmer/zero-kl-work), ported to the new home of the Bridge code. Megatron-Bridge is archived. Miles still uses the Bridge branch until it moves to a newer Megatron-LM.

## Changes

- Keep the final RMSNorm gain as stored. Subtracting one and adding it back in BF16 changed 1,163 of its 6,656 values. The decoder block norms stay zero-centered.
- Apply the query gain after normalization and before RoPE. Scale and soft-cap the logits in FP32.
- Keep the vision patch order flag on import and export. Older configs without the flag keep the previous order.

## Tests

Run in the image `radixark/miles@sha256:7326cfb11559ab62ee79cd66cf8a3ddfaa022b824c885a91902e181937ca518d` on a B300:

```bash test
git clone --filter=blob:none --no-checkout https://github.com/bzhng-development/Megatron-LM.git
cd Megatron-LM
git checkout --detach a6fa90ec2d3f9f9c7fd6dc6ffde5ffae7f062e05
PYTHONPATH="$PWD" /opt/sglang/bin/python3 -m pytest -q \
  tests/unit_tests/bridge/muse_glimmer/test_muse_glimmer.py \
  tests/unit_tests/determinism/kernels/test_muse_glimmer_vision.py
```

35 tests passed on B300.

A separate check on the real checkpoint preserved all 6,656 final gain values.

## Limits

- The bit-exact trainer results in the [Miles branch](https://github.com/bzhng-development/miles/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md) used the Bridge branch, not this one. A Miles run on this branch is untested.
- Covers text and still images. Video inputs were not tested.

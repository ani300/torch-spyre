# RFC 48 packing and decode probes

The compiler experiment is based on upstream main `9fe976e2a`. Its only
unmerged PR dependencies are:

| PR | Head | Purpose |
| --- | --- | --- |
| #6793 | `6722e66059` | Staggered top-k, sort, argmax and argmin |
| #6830 | `a47a5000d6` | RFC A17b broadcast `index_put` |
| #7227 | `0571fc195e` | Initialize fresh accumulators in scatter layout |
| #7228 | `cf6ae58565` | Remove bound carry identity self-copies |

Merged scan/count, loop, host-copy, active-count, padded-input clone and FP32
restickify fixes come from main. In particular, #7202 supersedes #7024 and
#6875 is included through main. PR #6872 remains excluded. The experiment keeps
this standalone probe tooling; earlier local compiler patches are removed.

The [probe script](rfc48_decode_probe.py) isolates packing, decode layout and
loop behavior. It imports PyTorch and torch-spyre and compares successful
results against independent CPU values. Run one hardware process at a time.

## Development environment

Use the lower-stack artifacts under `sentient/`, with senlib from the existing
`/opt/ibm/spyre/senlib` installation:

```bash
export DTI_PROJECT_ROOT=/mnt/devel/inductor_src
source /mnt/devel/inductor_src/torch-spyre-docs/scripts/dev-env.sh
export HF_HOME=/mnt/models/hf_cache
export PYTHONPATH="$PWD:$PYTHONPATH"
python tools/rfc48_decode_probe.py --case clone
```

The selected compiler worktree must stay first on `PYTHONPATH`. A working
sentient runtime, including `runtime/lib/libflex.so`, is required even to import
some of the compiler unit-test modules.

## Expert-ID contiguity

The `clone` probe requires expert IDs of shape `[128,32]`, stride `(32,1)`,
contiguous device output, and exact IDs in every lane. Both application branches
request `clone(memory_format=torch.contiguous_format)` after expansion.

## RFC A17b token-list packing

```bash
TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 python tools/rfc48_decode_probe.py --case a17b --tokens 512
TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 python tools/rfc48_decode_probe.py --case a17b --tokens 8192
TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 python tools/rfc48_decode_probe.py --case a17b-loop --tokens 512
```

A17b uses `destination.index_put((addresses,), token_ids)`. The destination is
`[E*T,32]`, unique INT32 row addresses are `[T,K]`, and INT32 token sticks are
`[T,1,32]`, broadcast over K. The address stick is on T. The probe checks every
destination element, including unwritten pad-token slots. Override `--experts`
and `--top-k` for smaller shapes. These cases use #6830.

The `a17b-loop` case packs the list and consumes it with a looped gather. It
isolates packing and gather from scan/count and the expert FFNs; it does not
validate the complete nested prefill path.

## Padded-input copies around loops

```bash
python tools/rfc48_decode_probe.py --case gather-loop --batch 32 --trips 3
```

This visits whole index sticks and gathers expert columns from an invariant
routing-score matrix, with a dynamic loop count computed inside the bundle.
Merged #7202 places an invariant whole-input padding clone before the outermost
consumer loop. If the loop writes the input, the clone remains beside its
consumer and joins the loop with `tiled=False`. Physical-coordinate validation
is retained. Existing regressions cover batches 1/8/32 and counts 3/1/4.

## Full-rank scatter diagnostic

```bash
python tools/rfc48_decode_probe.py --case scatter
python tools/rfc48_decode_probe.py --case expanded-index
python tools/rfc48_decode_probe.py --case index-copy
```

These diagnostic cases compare a materialized full-rank index with an index
expanded inside compilation and a row-indexed `index_copy` expression. They are
separate from the application's RFC A17b `index_put` packing expression. All
positions are unique, so duplicate sink writes cannot explain a failure here.

## Validation boundary

The previous numerical and performance measurements were made on an older
integration stack. They do not establish results on this rebuilt four-PR branch.
The rebuild report and current validation records are under
`analysis/moe-rfc48-four-pr-stack-20261215-192959/` in the shared workspace.

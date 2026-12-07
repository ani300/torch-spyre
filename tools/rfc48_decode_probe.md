# RFC 48 decode probes

The standalone [probe script](rfc48_decode_probe.py) isolates the decode failures encountered with RFC 48.
They import only PyTorch and torch-spyre, and compare successful device results
against independent CPU values. Run one process at a time on the accelerator.

Use the existing compiled lower stack under `sentient`:

```bash
export DTI_PROJECT_ROOT=/mnt/devel/inductor_src
source /mnt/devel/inductor_src/torch-spyre-docs/scripts/dev-env.sh
export HF_HOME=/mnt/models/hf_cache
export PYTHONPATH="$PWD:$PYTHONPATH"
python tools/rfc48_decode_probe.py --case clone
```

The clone probe requires `[128,32]`, stride `(32,1)`, contiguous device output,
and exact expert IDs in every lane. Both application branches now request
`clone(memory_format=torch.contiguous_format)` after the expert-ID expansion.

## Full-rank scatter index

```bash
python tools/rfc48_decode_probe.py --case scatter
python tools/rfc48_decode_probe.py --case expanded-index
python tools/rfc48_decode_probe.py --case index-copy
```

The `scatter` case intentionally reproduces the compiler failure. Its input is
a materialized `[128,32]` integer index; the other cases explicitly select
alternative interfaces. All positions are unique, so duplicate sink writes
cannot explain this failure.

| Case | Result with the compiled sentient stack |
| --- | --- |
| Materialized full-rank index | Deeptools index-stick/chunk-loop-order rejection |
| One-dimensional index expanded inside compile | Exact pass |
| `index_copy` using lane zero of the full-rank index | Exact pass |

The failure matches open
[torch-spyre issue 4409](https://github.com/torch-spyre/torch-spyre/issues/4409).
Deeptools `processDscHbmPagedTensors` chooses the expert dimension as the
innermost paged chunk loop. `processPagedTensorTransfers` then requires that
dimension to equal the index tensor's stick dimension, which is the dummy lane
dimension. The assertion is in `L3DlOpsScheduler.cpp:7789` in the source used
for the existing build. Explicit contiguity does not change those dimensions.

The successful alternatives isolate full-rank index handling; the application
continues to exercise the RFC's scatter operation directly.

## Padding-copy loop membership

```bash
python tools/rfc48_decode_probe.py --case gather-loop --batch 32 --trips 3
```

This visits whole index sticks and gathers expert columns from an invariant
routing-score matrix. The dynamic loop count is computed inside the bundle.
Before the fix it fails with `counted loop ... holds kernel ops that are not all
members of it`. The padding pass inserts an identity copy of a graph input
inside the consumer loop but does not register the copy with that loop.

The fix calls `join_consumer_loops(clone_buf, op, tiled=False)` in
`padding._clone_input_for_padding`: the copy is a member that moves the whole
input, with no per-trip tiled axes. The numerical probe passes with the fix.
Regression coverage checks batches 1/8/32 and dynamic counts 3/1/4. The fix
applies independently to main, without any unmerged MoE PRs.

After this fix, full application decode clears the membership rejection and
reaches a separate active-count layout guard: `active_count buffer buf19 is
stored DL16_TO_FP32: its first physical value is not its first logical value`.
This is a rejection of the count's physical arrangement; successful execution
of complete application decode has not been established.

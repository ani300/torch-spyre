# RFC 48 packing and decode probes

The standalone [probe script](rfc48_decode_probe.py) isolates packing, decode layout, and loop behavior encountered with RFC 48.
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

| Case | Result with the earlier compiled sentient stack |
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

The successful alternatives isolate full-rank index handling. The application
now uses the RFC's row-indexed A17b `index_put` expression described below.

## Padding-copy loop membership

```bash
python tools/rfc48_decode_probe.py --case gather-loop --batch 32 --trips 3
```

This visits whole index sticks and gathers expert columns from an invariant
routing-score matrix. The dynamic loop count is computed inside the bundle.
Before the fix it fails with `counted loop ... holds kernel ops that are not all
members of it`. The padding pass inserts an identity copy of a graph input
inside the consumer loop but does not register the copy with that loop.

Merged torch-spyre #7202 supersedes #7024. In
`padding._clone_input_for_padding`, an invariant input copy runs once before
the outermost consumer loop. If that loop writes the input, the copy stays
beside the consumer and uses `join_consumer_loops(clone_buf, op, tiled=False)`.
The physical-coordinate validation from #7024 is retained. Regression coverage
checks batches 1/8/32 and dynamic counts 3/1/4.

Before torch-spyre #7058, application decode cleared the membership rejection
and reached a separate active-count layout guard: `active_count buffer buf19 is
stored DL16_TO_FP32: its first physical value is not its first logical value`.
The merged origin-read fix accepts lane zero of this arrangement. Batch-8
decode now passes at E=128, K=8, H=M=64 on the refreshed integration stack;
Gemma model-dimension decode remains a separate validation task.

## A17b row-indexed token-list packing

```bash
TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 python tools/rfc48_decode_probe.py --case a17b --tokens 512
TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 python tools/rfc48_decode_probe.py --case a17b --tokens 8192
TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 python tools/rfc48_decode_probe.py --case a17b-loop --tokens 512
```

A17b uses `destination.index_put((addresses,), token_ids)`, with destination
`[E*T,32]`, unique INT32 row addresses `[T,K]`, and INT32 token sticks
`[T,1,32]` broadcast over K. The address stick is on T, matching the RFC.
The probe compares every destination element against its CPU reference,
including unwritten slots initialized to the pad token T. Override
`--experts` and `--top-k` to check smaller shapes.

These cases require torch-spyre #6830 or its equivalent fixes. With the PR
applied to the RFC48 integration stack, A17b passes at T64/E4/K2,
T512/E128/K8, and T8192/E128/K8. The `a17b-loop` case also passes at
T512/E128/K8: it packs the list and consumes it in one looped gather,
without scan/count operations or FFNs. This does not validate complete
nested prefill, which still reports a device compute fault on this stack.

## December 13 compiler and lower-stack refresh

The integration branches include upstream main `79fc9daac` and the current
open heads of #6872, #6875, #7024, #6830, #6848, and #6793. This refresh
updates #6848 to `4597f1111` and adds the updated, non-draft #6793 at
`4caad9ef4`. The final versions of #6627 and #6687 are now supplied by main.
The local virtual leading-gap FP32-pair host-copy handling is retained.

The refreshed `sentient/` Flex exposes
`createStream(RuntimeStreamPriority, bool)`. Both stream creation sites
call that API directly. The native extension was rebuilt with collective
support enabled:

```bash
USE_SPYRE_CCL=1 python setup.py build_ext --inplace --force
```

Flex, libaiupti, and spyre-comms resolve under `sentient/`; the compiler is
`sentient/deeptools/bin/dbo-opt`. Senlib remains under `/opt/ibm/spyre/senlib`.
The CCL constructor is present; multi-card execution remains unvalidated.

On this rebuild, 28 stream, copy, padded-input-clone, and changing-count
checks pass with five passing subtests. A17b is exact at 8192 tokens.
HF batch-8 decode passes at E=128, K=8, H=M=64, with maximum absolute error
`1.706e-5`. Full HF 512-token prefill still reports `ComputeHardwareError`
`0x9b01`. These small-FFN checks do not establish Gemma model-dimension
decode or performance.

The dynamic BERT MLM-head case from #6848's failing CI suite passes with
the integrated clone-membership fix. Its stale expected-failure marker
is removed on the experiment. The refresh report and per-case logs are
under `analysis/moe-rfc48-branch-refresh-20261213-202248/` in the shared
workspace; they also record the staggered selection test results.

## December 14 removal of PR #6872

The compiler experiment reverses #6872's coordinate-based page-size lookup
and added scatter page-splitting rule while retaining the other integrated
fixes. The RFC `index_put` packing step now uses 32 cores instead of eight.
Isolated T8192/E128/K8/G512 packing produces bit-exact token lists and counts
without either PR contribution.

Complete TP1 Gemma 4 26B-A4B layer-0 checks with the existing `sentient/`
build pass at HF T8192 prefill and decode batches 1 and 8, using fresh
compiler caches. The balanced-routing HF T512 control also passes. Real-router
HF and SI T512 retain the shared independent-reference discrepancy while
producing outputs bit-exact to the stack containing #6872. The T8192 HF
output is also bit-exact. These routed-layer checks use real FP16 weights
and synthetic normalized inputs; they do not validate end-to-end generation
or multi-card execution. No new compiler or hardware error appears.

The indirect-access internal unit suite passes all 82 tests. Compiler
all-file pre-commit passes. The removal and its full-path results are recorded
under `analysis/moe-rfc48-without-pr6872-20261214/` in the shared workspace.

## December 15 replacement of PR #7024 with merged PR #7202

The compiler experiment applies upstream commit `3d91caf90` over its existing
validated stack. `_clone_input_for_padding` matches the merged upstream function
exactly. Invariant graph-input clones now run before all enclosing loops;
inputs written by a loop retain a registered copy on each iteration. The
existing physical-coordinate rejection remains in place, and the upstream
transposed-tile matmul regression is included. PR #6872 remains removed.

The padding test configuration check finds no missing tests, duplicates,
unlabeled cases, or dead patterns. Hardware revalidation could not start because
`sentient/runtime/lib/libflex.so` was absent while the lower stack was being
rebuilt. Earlier numerical and timing results above predate this replacement.
The replacement report is under
`analysis/moe-rfc48-replace-7024-with-7202-20261215/` in the shared workspace.

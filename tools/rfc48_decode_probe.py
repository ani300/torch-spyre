# Copyright 2025 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Standalone reproducers for RFC 48 decode layout and loop failures."""

import argparse
import warnings

import torch
import torch_spyre
from torch_spyre._inductor.wsr import for_each_tile
from torch_spyre.ops.fallbacks import FallbackWarning


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=("clone", "scatter", "expanded-index", "index-copy", "gather-loop"),
        default="scatter",
    )
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--trips", type=int, choices=(1, 2, 3, 4), default=3)
    args = parser.parse_args()
    warnings.filterwarnings("error", category=FallbackWarning)
    print(f"torch={torch.__version__}; torch_spyre={torch_spyre.__file__}", flush=True)

    if args.case == "gather-loop":

        def selected_columns(score, ids, count):
            def body(carry, tiles):
                index, weights = tiles
                return carry + weights.index_select(1, index.squeeze(0)), None

            return for_each_tile(
                body,
                (ids, score),
                dims=(0, None),
                tile_size=1,
                init=torch.zeros(
                    (score.shape[0], 32), device=score.device, dtype=score.dtype
                ),
                active_count=count.abs(),
            )[0]

        score = (torch.arange(args.batch * 128).reshape(args.batch, 128) % 13).to(
            torch.float16
        ) / 64
        ids = torch.tensor([2, 4, 65, 127], dtype=torch.int64)
        index_table = ids[:, None].expand(-1, 32).contiguous()
        count = torch.full((1, 32), float(args.trips))
        expected = score.float().index_select(1, ids[: args.trips]).sum(1, keepdim=True)
        expected = expected.expand(args.batch, 32)
        compiled = torch.compile(selected_columns, fullgraph=True, dynamic=False)
        result = compiled(score.to("spyre"), index_table.to("spyre"), count.to("spyre"))
    elif args.case == "clone":

        def clone_ids(ids):
            return (
                ids[:, None].expand(-1, 32).clone(memory_format=torch.contiguous_format)
            )

        ids = torch.arange(128, dtype=torch.int32)
        expected = clone_ids(ids)
        result = torch.compile(clone_ids, fullgraph=True, dynamic=False)(
            ids.to("spyre")
        )
        assert result.is_contiguous() and result.stride() == (32, 1)
        print(
            f"contiguous={result.is_contiguous()}; stride={result.stride()}", flush=True
        )
    else:

        def scatter_ids(ids, positions):
            source = (
                ids[:, None].expand(-1, 32).clone(memory_format=torch.contiguous_format)
            )
            output = torch.full((129, 32), 128, dtype=ids.dtype, device=ids.device)
            if args.case == "expanded-index":
                index = positions.long()[:, None].expand(-1, 32)
                return output.scatter(0, index, source)
            if args.case == "index-copy":
                return output.index_copy(0, positions[:, 0].long(), source)
            return output.scatter(0, positions.long(), source)

        ids = torch.arange(128, dtype=torch.int32)
        positions = torch.arange(128, dtype=torch.int32).flip(0)
        if args.case != "expanded-index":
            positions = positions[:, None].expand(-1, 32).contiguous()
        expected = scatter_ids(ids, positions)
        result = torch.compile(scatter_ids, fullgraph=True, dynamic=False)(
            ids.to("spyre"), positions.to("spyre")
        )

    torch.testing.assert_close(result.cpu().float(), expected.float(), rtol=0, atol=0)
    print(f"PASS {args.case}; output shape={tuple(result.shape)}", flush=True)


if __name__ == "__main__":
    main()

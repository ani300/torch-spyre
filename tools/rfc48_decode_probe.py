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


"""Standalone reproducers for RFC 48 packing, decode layout, and loop failures."""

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
        choices=(
            "clone",
            "scatter",
            "expanded-index",
            "index-copy",
            "gather-loop",
            "a17b",
            "a17b-loop",
        ),
        default="scatter",
    )
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--trips", type=int, choices=(1, 2, 3, 4), default=3)
    args = parser.parse_args()
    warnings.filterwarnings("error", category=FallbackWarning)
    print(f"torch={torch.__version__}; torch_spyre={torch_spyre.__file__}", flush=True)

    if args.case in ("a17b", "a17b-loop"):
        from torch_spyre._C import SpyreTensorLayout

        tokens, experts, top_k = args.tokens, args.experts, args.top_k
        generator = torch.Generator().manual_seed(48)
        selected = (
            torch.rand(tokens, experts, generator=generator).topk(top_k, 1).indices
        )
        membership = torch.zeros(tokens, experts, dtype=torch.bool).scatter(
            1, selected, True
        )
        slots = (membership.cumsum(0) - 1).gather(1, selected)
        addresses = (selected * tokens + slots).to(torch.int32)
        ids = (
            torch.arange(tokens, dtype=torch.int32)
            .reshape(tokens, 1, 1)
            .expand(tokens, 1, 32)
            .contiguous()
        )

        def pack_ids(ids, addresses):
            destination = torch.full(
                (experts * tokens, 32), tokens, dtype=ids.dtype, device=ids.device
            )
            return destination.index_put((addresses,), ids)

        expected = pack_ids(ids, addresses)
        torch.zeros(1).to("spyre")
        layout = SpyreTensorLayout([tokens, top_k], [top_k, 1], torch.int32, [1, 0])
        ids_device = ids.to("spyre")
        addresses_device = addresses.to("spyre", device_layout=layout)
        if args.case == "a17b":
            result = torch.compile(pack_ids, fullgraph=True, dynamic=False)(
                ids_device, addresses_device
            )
        else:
            values = torch.cat((ids[:, 0, :], torch.zeros(1, 32, dtype=torch.int32)))
            expected = values[
                expected.reshape(experts, tokens, 32)[:, :, 0].long()
            ].sum(0, dtype=torch.int32)

            def pack_and_gather(ids, addresses, values):
                packed = pack_ids(ids, addresses).reshape(experts, tokens, 32)

                def body(carry, tiles):
                    expert_ids, source = tiles
                    rows = expert_ids.squeeze(0)[:, 0].long()
                    return carry + source.index_select(0, rows), None

                return for_each_tile(
                    body,
                    (packed, values),
                    dims=(0, None),
                    tile_size=1,
                    init=torch.zeros(
                        (tokens, 32), dtype=values.dtype, device=values.device
                    ),
                )[0]

            result = torch.compile(pack_and_gather, fullgraph=True, dynamic=False)(
                ids_device, addresses_device, values.to("spyre")
            )
    elif args.case == "gather-loop":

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

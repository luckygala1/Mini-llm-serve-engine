"""Compare fixed MLP GEMV schedules with the installed Shared-W4 implementations."""
import argparse
from itertools import permutations
import json
from pathlib import Path
from statistics import median

from safetensors import safe_open
import torch
from torch.utils.cpp_extension import load

from mini_llm.ops.int4_linear import extension
from workload import MODEL_SHA, sha256


LAYERS = (0, 7, 15, 23, 31, 39, 47, 55, 63)
SHAPES = {"gate_up": (34816, 5120), "down": (5120, 17408)}


def load_weights(file, name):
    n, k = SHAPES[name]
    roles = ("down_proj",) if name == "down" else ("gate_proj", "up_proj")
    arms = []
    with safe_open(str(file), framework="pt", device="cpu") as weights:
        keys = weights.keys()
        for layer in LAYERS:
            stems = [next(key for key in keys if key.endswith(
                f".layers.{layer}.mlp.{role}.weight_packed")).removesuffix(".weight_packed")
                     for role in roles]
            packed = torch.cat([weights.get_tensor(key + ".weight_packed") for key in stems]).view(torch.uint8)
            scales = torch.cat([weights.get_tensor(key + ".weight_scale") for key in stems]).cuda()
            assert packed.shape == (n, k // 2) and scales.shape == (n, k // 128)
            if name == "down":
                layout = packed.reshape(n, k // 1024, 2, 4, 32, 2)
                words = layout.permute(0, 1, 3, 4, 2, 5).contiguous()
                assert torch.equal(layout, words.permute(0, 1, 4, 2, 3, 5))
            else:
                layout = packed.view(n // 2, 2, k // 4, 2)
                words = layout.permute(0, 2, 1, 3).contiguous()
                assert torch.equal(layout, words.permute(0, 2, 1, 3))
            minimum = (-8 * scales.float()).bfloat16()
            assert torch.isfinite(scales).all() and torch.equal(minimum.float(), -8 * scales.float())
            arms.append((words.view_as(packed).cuda(), scales, minimum))
    return arms


def compare(reference, value):
    assert reference.dtype == value.dtype == torch.float32
    assert torch.isfinite(reference).all() and torch.isfinite(value).all()
    mismatches = int((reference.view(torch.int32) != value.view(torch.int32)).count_nonzero())
    diff = reference.double() - value.double()
    return dict(fp32_bitwise_equal=mismatches == 0, fp32_mismatches=mismatches,
                fp32_max_abs=float(diff.abs().max()),
                bf16_mismatches=int((reference.bfloat16().view(torch.int16) !=
                                     value.bfloat16().view(torch.int16)).count_nonzero()))


def benchmark(file, name, ops):
    n, k = SHAPES[name]
    buffers = load_weights(file, name)
    rng = torch.Generator(device="cuda").manual_seed(5090 + k)
    x = torch.randn(k, dtype=torch.bfloat16, device="cuda", generator=rng)
    alternate = -x.roll(113)
    baseline = ops["production"]
    accuracy = {key: [] for key in ops}
    for index, x1 in enumerate((x, alternate)):
        for layer, weights in zip(LAYERS, buffers, strict=True):
            ref = baseline(*weights, x1, 128)
            for key, op in ops.items():
                item = compare(ref, op(*weights, x1, 128))
                accuracy[key].append(dict(input=index, layer=layer, **item))

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for op in ops.values():
            for weights in buffers:
                op(*weights, x, 128)
    torch.cuda.current_stream().wait_stream(side)
    graphs, outputs = {}, {}
    for key, op in ops.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(2):
                for weights in buffers:
                    final = op(*weights, x, 128)
        graphs[key], outputs[key] = graph, final

    x.copy_(alternate)
    ref = baseline(*buffers[-1], x, 128)
    replay = {}
    for key, graph in graphs.items():
        graph.replay()
        replay[key] = compare(ref, outputs[key])
        for _ in range(6):
            graph.replay()
    torch.cuda.synchronize()

    names = tuple(ops)
    times = {key: [] for key in names}
    for order in tuple(permutations(names)) * 2:
        for key in order:
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(10):
                graphs[key].replay()
            b.record()
            b.synchronize()
            times[key].append(a.elapsed_time(b) * 1000 / (20 * len(buffers)))
    drops = {key: [100*(1 - trial/ref) for ref,trial in zip(times["production"], arr, strict=True)]
             for key,arr in times.items()}
    result = dict(shape=[n,k], physical_layout="paired_round" if name == "down" else "adjacent_rows",
                  accuracy=accuracy, changed_input=replay, samples_us=times,
                  median_us={key: median(v) for key,v in times.items()},
                  paired_drops_pct=drops, paired_median_drop_pct={key: median(v) for key,v in drops.items()},
                  wins={key: sum(x > 0 for x in v) for key,v in drops.items()})
    print("MLP_SCHEDULE_RESULT",name,result["median_us"],result["paired_median_drop_pct"], flush=True)
    return result


@torch.inference_mode()
def run(args):
    from mini_llm.ops import _int4_gemv_group128

    assert sha256(args.checkpoint) == MODEL_SHA
    assert torch.cuda.get_device_capability() == (12, 0)
    source = Path(__file__).with_name("mlp_schedule.cu")
    ext = load(name="mlp_schedule_probe", sources=[str(source)], extra_cflags=["-O3"],
               extra_cuda_cflags=["-O3","-lineinfo","--ptxas-options=-v"], verbose=True)
    report = dict(complete=False, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  model_sha256=MODEL_SHA, source_sha256=sha256(source),
                  production_so_sha256=sha256(Path(_int4_gemv_group128.__file__)),
                  candidate_so_sha256=sha256(Path(ext.__file__)),
                  candidate_so_path=ext.__file__, layer_ids=LAYERS, cases={})
    cases = {
        "gate_up": dict(production=extension("gemv_group128_vec4_paired_gate_up"),
                        groups2=ext.gate_groups_2, groups5=ext.gate_groups_5),
        "down": dict(production=extension("gemv_group128_vec4_paired_down"),
                     pairs1=ext.down_pairs_1, pairs2=ext.down_pairs_2),
    }
    for shape, ops in cases.items():
        report["cases"][shape] = benchmark(args.checkpoint, shape, ops)
        torch.cuda.empty_cache()
    report["complete"] = True
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print("MLP_SCHEDULE_PROBE_COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    opts = p.parse_args()
    assert not opts.output.exists()
    run(opts)

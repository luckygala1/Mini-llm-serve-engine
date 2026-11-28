"""Measure lossless BF16 LM-head storage opportunities without allocating GPU memory."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np


def analyze(weights):
    with weights.open("rb") as file:
        header_size, = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(header_size))
    meta = header["lm_head.weight"]
    assert meta["dtype"] == "BF16"
    rows, columns = meta["shape"]
    assert columns % 256 == 0
    begin, end = meta["data_offsets"]
    assert end-begin == 2*rows*columns
    words = np.memmap(weights, dtype="<u2", mode="r", offset=8+header_size+begin,
                      shape=(rows,columns))
    exponent_hist = np.zeros(256,dtype=np.int64)
    prefix_hist = np.zeros(512,dtype=np.int64)
    span_hist = {tile:np.zeros(256,dtype=np.int64) for tile in (32,64,128,256)}
    for offset in range(0, rows, 256):
        u = words[offset:offset+256]
        exp = (u >> 7) & 255
        exponent_hist += np.bincount(exp.ravel(), minlength=256)
        prefix_hist += np.bincount((u >> 7).ravel(), minlength=512)
        for tile, counts in span_hist.items():
            group = exp.reshape(-1,tile)
            span = group.max(axis=1) - group.min(axis=1)
            counts += np.bincount(span, minlength=256)
    assert exponent_hist.sum()==prefix_hist.sum()==rows*columns
    assert exponent_hist[255]==0
    top_order = np.argsort(-exponent_hist, kind="stable")
    models={}
    for bits in (3,4,5):
        common = (1<<bits)-1
        coverage = exponent_hist[top_order[:common]].sum()/exponent_hist.sum()
        # Inline 1 escape code leaves the mantissa and sign in the main
        # stream; each escape needs its exact 8-bit exponent in a side stream.
        models[str(bits)]=dict(common_exponents=top_order[:common].tolist(),
                               escape_fraction=1-coverage,
                               ideal_bits_per_weight=8+bits+8*(1-coverage))
    tiles={}
    for tile,counts in span_hist.items():
        assert counts.sum()*tile==rows*columns
        tiles[str(tile)]={
            "span_histogram":counts.tolist(),
            "fits_four_bit_delta_fraction":float(counts[:16].sum()/counts.sum()),
            "fits_five_bit_delta_fraction":float(counts[:32].sum()/counts.sum()),
        }
    return dict(shape=meta["shape"],raw_bytes=end-begin,weights=rows*columns,
                exponent_histogram=exponent_hist.tolist(),
                sign_and_exponent_histogram=prefix_hist.tolist(),
                ideal_escape_codes=models,tile_exponent_spans=tiles)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("weights",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=analyze(args.weights)
    with args.output.open("x") as output:
        json.dump(result,output,indent=2,allow_nan=False)
        output.write("\n")

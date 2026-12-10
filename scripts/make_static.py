"""Writes a fixed-shape copy of the SigLIP text encoder so CoreML (ANE/GPU) can run it.
Usage: python3 scripts/make_static.py <src.onnx> <dst.onnx> <batch> <seq>   (needs: pip install onnx)"""
import sys
import onnx

src, dst, batch, seq = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
m = onnx.load(src)
dims = m.graph.input[0].type.tensor_type.shape.dim
dims[0].dim_value, dims[1].dim_value = batch, seq
onnx.save(m, dst)

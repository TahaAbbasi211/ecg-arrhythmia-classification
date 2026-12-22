"""Check offline CNN FP32 and dynamic INT8 head on outer DS1 validation patients."""

import time
import numpy as np
import torch
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from src.metrics import metrics, matrix
from src.deep_learning import BeatNet
from src.research import REPORT, RUN, save, CFG
from src.grouped import folds


def run():
    torch.set_num_threads(2)
    d = np.load(RUN / "dev.npz")
    _, va = next(folds(d["y"], d["g"], CFG["folds"]))
    x = torch.tensor(d["beats"][va], dtype=torch.float32)
    x = ((x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-6))[:, None, :]
    net = BeatNet("cnn")
    net.load_state_dict(torch.load(RUN / "cnn-weighted-best.pt", weights_only=True, map_location="cpu"))
    net.eval()
    ref = net(x, None).detach().numpy()
    path = RUN / "cnn.onnx"
    quant = RUN / "cnn-int8.onnx"
    torch.onnx.export(
        net,
        (x[:1], None),
        path,
        input_names=["wave"],
        output_names=["logits"],
        dynamic_axes={"wave": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    result = {}
    for file in (path, quant):
        if file == quant:
            quantize_dynamic(
                path, quant, op_types_to_quantize=["MatMul", "Gemm"], weight_type=QuantType.QInt8
            )
        start = time.perf_counter()
        session = ort.InferenceSession(str(file), options, providers=["CPUExecutionProvider"])
        load = time.perf_counter() - start
        times = []
        for _ in range(4):
            start = time.perf_counter()
            out = session.run(None, {"wave": x.numpy()})[0]
            times.append(time.perf_counter() - start)
        result[file.name] = dict(
            bytes=file.stat().st_size,
            seconds=times[1:],
            load=load,
            delta=abs(ref - out).max(),
            changed=(ref.argmax(1) != out.argmax(1)).sum(),
            metrics=metrics(matrix(d["y"][va], out.argmax(1))),
        )
        save(REPORT / "edge.json", result)


if __name__ == "__main__":
    run()

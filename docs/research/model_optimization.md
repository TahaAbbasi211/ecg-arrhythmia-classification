# Optimization decisions
Dynamic INT8 quantization restricted to MatMul/Gemm increased ONNX size from 28,606 to 30,909 bytes. It changed 23 of 13,336 predictions, with maximum logit difference 0.03117 and macro F1 decreasing from 0.6454 to 0.6446. No calibration set was used. Reject this conversion. The [measurements](results/edge.json) include load and three warm runs. No benefit established for additional pruning, FP16 or quantization-aware training. Keep the classical engine.

The [batch evaluator](../../src/batch.py) vectorizes traversal of validated JSON. Small samples were slower. It remains optional and does not change the default scalar path.

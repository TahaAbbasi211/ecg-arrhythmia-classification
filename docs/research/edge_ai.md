# Edge inference
[Registry](../../export/registry.json) describes the single deployment model. The JSON uses float64 thresholds and rounded leaves. Cached SOS sections and Dart background isolates avoid coefficient design and model training on the device. CI verifies asset identity, schema, ordered features, weights, class mapping and version metadata.

The [ONNX experiment](results/edge.json) exported the weighted CNN with opset 18 and checked CPU execution against PyTorch. FP32 was 28,606 bytes, maximum absolute logit difference 3.34e-6 and zero label changes. This tests tensor conversion only. No Android neural runtime is bundled. File size excludes runtime libraries and signal processing.

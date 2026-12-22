# Offline waveform experiments
The [PyTorch module](../../src/deep_learning.py) uses three strided Conv1d layers, batch normalization, SiLU, global average pooling and a dropout head. Standardize each beat independently. Temporal mode adds a bidirectional 16-unit LSTM over three contiguous beats, repeating recording endpoints. A hybrid concatenates neighboring RR in seconds to the single-beat embedding. Both context models use future data.

The first held-out DS1 fold has records 106, 114, 116, 124, 215 and 220. The other DS1 records supply training data. The center must be N/S/V for training. F remains scored on validation. Windows never cross recordings. Use [training commands](../training.md). The loop saves model, AdamW state, plateau scheduler, RNG, history and best validation checkpoint. Patience is five epochs. Seeds constrain stochastic behavior but do not guarantee identical execution across hardware.

Three CPU epochs per run exercise the pipeline. CUDA, convergence, multi-seed variation, independent neural test evaluation and physical-device performance remain open. No neural artifacts ship in either app.

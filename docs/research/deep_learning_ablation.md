# CNN loss and augmentation
The same split and three CPU epochs produced best validation macro F1 of [0.619 with cross entropy](results/cnn-ce.json), [0.608 with focal loss](results/cnn-focal.json) and [0.645 with balanced weights](results/cnn-weighted.json). With [training-only perturbations](results/cnn-weighted-aug.json) the weighted model peaked at 0.652 before dropping to 0.584. Multiplying standardized beats by 0.95–1.05 and adding Gaussian noise of SD 0.01 preserves indices. Label preservation has not been independently adjudicated. Do not select augmentation on this single comparison.

![Weighted CNN learning curve](results/cnn-weighted.svg)

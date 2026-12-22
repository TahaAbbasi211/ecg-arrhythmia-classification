# Development trade-offs
[Classical results](results/classical.json) on identical DS1 grouped folds. The N and V decision multipliers stay at 1 and 0.5.

| Model | S multiplier | Macro F1 | S precision | S recall | S F1 |
|---|---:|---:|---:|---:|---:|
| Standardized balanced logistic |0.25|0.569|0.059|0.392|0.102|
| HGB conservative |0.1|0.735|0.394|0.348|0.370|
| HGB reference |0.25|0.734|0.344|0.396|0.368|
| HGB sensitive |1|0.725|0.282|0.455|0.348|

The small advantage in pooled macro F1 for the conservative mode comes with lower S recall. These are exploratory operating points. [Nested weight selection](results/C.json) yielded macro F1 0.718, S F1 0.382 and V F1 0.798. The inner procedure selected different V costs across folds. No production change.

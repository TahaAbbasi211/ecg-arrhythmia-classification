# External validation on SVDB
All [78 recordings](results/D.csv) were included with channel zero at 128 Hz and frozen weights. Of 184,582 mapped references, 184,331 matched one of 188,505 detections. Mean absolute offset was 18.70 ms. Of 188,349 classified detections, 184,183 matched a reference and 184,118 remained after excluding Q.

[Results](results/D.json) show 91.54% matched accuracy, macro F1 0.720 (record bootstrap 0.660–0.781), S F1 0.411 and S recall 0.363. Aligned macro F1 was 0.712 and full macro F1 fell to 0.679. Matched results omit the cost of 4,166 unmatched classified events. Neither the selection of candidates nor temperature fitting used these records.

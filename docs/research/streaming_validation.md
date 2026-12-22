# Replay validation
[Measured run](results/stream.json) on the 60 s record 100 sample used 240 packets of 90 samples. Of 73 offline classes, 72 paired with buffered events and all paired labels agreed. Signal-time delay percentiles 5/50/95 were 2.21/3.16/8.05 s. Processing p95 was 75.0 ms per packet. Instantaneous replay throughput was 10,837 source samples/s. Provisional candidate offsets compare against offline detections rather than annotations.

Virtual 2× playback with 45-sample packets and ±40 ms jitter also matched 72. At 1% packet loss plus Gaussian noise (SD 0.01), one gap reset state and only 66 events paired. The simulator adjusts timestamps without sleeping. Processing time excludes network, sensor acquisition, real scheduling and display. No sustained real-time guarantee.

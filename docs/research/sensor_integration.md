# Future sensor adapters
Implement Source as an iterator of Packet(start, arrival, samples). Use increasing integer sample offsets and monotonic arrival seconds, with a known rate and one calibrated lead. Drop corrupt packets and preserve the gap in the next offset. Out-of-order packets are rejected. Recreate Buffered on a rate or lead change.

No sensor was connected. Verify lead mapping, clock drift, packet framing, consent, loss recovery and electrical acquisition independently before integrating BLE or serial. No hardware permissions were added.

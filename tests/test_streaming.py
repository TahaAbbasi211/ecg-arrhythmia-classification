import numpy as np
import pytest
from src.streaming import Buffered, Packet, replay


def test_gap_and_order(bundle):
    reader = Buffered(360, bundle)
    packets = list(replay(np.ones(900), 360))
    reader.push(packets[0])
    reader.push(packets[2])
    assert reader.gaps == 1 and len(reader.raw) == 90
    with pytest.raises(ValueError):
        reader.push(packets[1])
    with pytest.raises(ValueError):
        reader.push(Packet(270, 2.0, np.array([np.nan])))
    assert list(replay(np.ones(100), 360, loss=1)) == []

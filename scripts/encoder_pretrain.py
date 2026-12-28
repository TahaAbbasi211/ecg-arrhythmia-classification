"""Masked self-supervision on MIT-BIH DS1 waveforms. No annotation files are read."""

from pathlib import Path
import numpy as np
import wfdb
from scripts.train_v3 import DS1, fast_filtfilt_sos
from scripts.dig_cache import parts
from scripts.verify_assets import digest
from src.datasets import spec
from src import portable, pipeline
from src.ecg_encoder import filtered, patches, encode
from src.research import REPORT, save


def examples():
    # 201 and 202 belong to the same person.
    evaluation = {int(k) for rows in parts().values() for d, k in rows if d == "mitdb"}
    if set(DS1) & evaluation or 202 in evaluation:
        raise ValueError("Encoder subject overlap")
    _, det = pipeline._load_sos()
    for k in DS1:
        r = wfdb.rdrecord(str(Path(spec("mitdb")["path"]) / str(k)))
        z = filtered(r.p_signal, r.fs, fast_filtfilt_sos)
        p = np.asarray(
            portable.detect_rpeaks(z[:, r.sig_name.index("MLII")], det, filter_fn=fast_filtfilt_sos), int
        )
        x = patches(z, p)
        print(k, len(x), flush=True)
        yield x


def train(w):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(137)
    net = nn.Sequential(nn.Linear(96, 96), nn.Tanh(), nn.Linear(96, 32), nn.Tanh())
    decoder = nn.Sequential(nn.Linear(32, 96), nn.Tanh(), nn.Linear(96, 96))
    opt = torch.optim.AdamW([*net.parameters(), *decoder.parameters()], lr=0.002)
    data = torch.from_numpy(w.reshape(-1, 96))
    losses = []
    for step in range(1600):
        batch = data[torch.randint(len(data), (384,))]
        mask = (torch.rand(384, 12) < 0.30).repeat_interleave(8, dim=1)
        noisy = (batch + 0.06 * torch.randn_like(batch)).masked_fill(mask, 0.0)
        h = net(noisy)
        clean = net(batch)
        weight = 0.25 + mask.float()
        loss = (
            ((decoder(h) - batch).square() * weight).mean()
            + 0.25 * (h - clean.detach()).square().mean()
            + 0.25 * (decoder(clean) - batch).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    with torch.no_grad():
        state = dict(
            layers=[dict(w=layer.weight.numpy(), b=layer.bias.numpy()) for layer in (net[0], net[2])],
            records=list(DS1),
            beats=len(w),
            first100=np.mean(losses[:100]),
            last100=np.mean(losses[-100:]),
        )
        expected = nn.functional.normalize(net(torch.from_numpy(w[:64])), dim=-1)
        np.testing.assert_allclose(encode(w[:64], state), expected.numpy(), atol=2e-6)
    return state


if __name__ == "__main__":
    state = train(np.concatenate(list(examples())))
    state["sources"] = {
        p.as_posix(): digest(p)
        for p in (Path("src/ecg_encoder.py"), Path("scripts/encoder_pretrain.py"))
    }
    save(REPORT / "encoder-ssl.json", state)
    print(state["beats"], state["first100"], state["last100"])

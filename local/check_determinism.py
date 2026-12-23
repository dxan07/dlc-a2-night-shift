"""Train both networks twice for two epochs with seed 42 and require bit-identical weights.
Uses training data only. The full run starts only if this check passes."""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "src")]
from common import *
from predict import CharCNN, LogLSTM, encode_events, encode_urls
u, g = load_split("url", "train").head(60000), load_split("log", "train")
uv = {c: i + 2 for i, c in enumerate(sorted(set("".join(u.URL))))}; gv = {e: i + 2 for i, e in enumerate(sorted(set(" ".join(g.events).split())))}
DATA = {"CNN": (lambda: CharCNN(len(uv) + 2), (encode_urls(u.URL, uv, 75),), u.y), "LSTM": (lambda: LogLSTM(len(gv) + 2), encode_events([s.split() for s in g.events], gv, 50), g.y)}
def train(make, X, y):
    set_seed(); m = make().to(DEVICE); y = torch.tensor(y.values, dtype=torch.float32)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=((y == 0).sum() / (y == 1).sum()).to(DEVICE)); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(2):
        for idx in torch.randperm(len(y)).split(256):
            opt.zero_grad(); loss_fn(m(*[x[idx].to(DEVICE) for x in X]), y[idx].to(DEVICE)).backward(); opt.step()
    return torch.cat([p.detach().flatten().cpu() for p in m.parameters()])
lines, ok = [f"device: {DEVICE}, torch {torch.__version__}"], True
for name, (make, X, y) in DATA.items():
    d = float((train(make, X, y) - train(make, X, y)).abs().max()); ok &= d == 0
    lines.append(f"{name}: largest weight difference between two trainings = {d}")
lines.append("PASSED" if ok else "FAILED"); print("\n".join(lines))
(ROOT / "logs").mkdir(exist_ok=True); (ROOT / "logs" / "determinism_check.txt").write_text("\n".join(lines), encoding="utf-8")
sys.exit(0 if ok else 1)

"""How much do target-encoder tokens vary across frames? (->0 = representation collapse)"""
import sys
import numpy as np
import torch
from models.world import WorldModel

run = sys.argv[1]
ck = torch.load(f"runs/{run}/ckpt.pt", map_location="cuda", weights_only=False)
eps = list(np.load("runs/eval_cache_T200_n48.npz", allow_pickle=True)["eps"])[:8]
frames = torch.from_numpy(np.stack([e["frames"] for e in eps])).cuda()
for name, sd in (("init", None), (f"step {ck['step']}", ck["model"])):
    m = WorldModel(ck["args"]["kind"]).cuda().eval()
    if sd is not None:
        m.load_state_dict(sd)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        z = m.targets(frames).float()  # (B,T,64,D)
    across_frames = z.std(dim=(0, 1)).mean().item()          # same patch position, different frames
    across_patch = z.std(dim=2).mean().item()                # same frame, different patches
    adj = (z[:, 1:] - z[:, :-1]).pow(2).mean().sqrt().item() # change between consecutive frames
    print(f"{name:>9}: std across frames {across_frames:.3f} | across patches {across_patch:.3f} | "
          f"consecutive-frame change {adj:.3f}")

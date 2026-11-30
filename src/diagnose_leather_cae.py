import json, os
import numpy as np, torch
from cae_common import *
home = os.path.expanduser("~")
dev = "cuda"
ck = torch.load(f"{home}/results/cae_leather/cae_leather.pt", map_location=dev)
m = CAE().to(dev); m.load_state_dict(ck["state_dict"]); m.eval()
root = f"{home}/datasets/MVTec_split/leather"
B = 32  # border band in pixels
inner = np.zeros((SIZE, SIZE), bool); inner[B:SIZE - B, B:SIZE - B] = True
out = []
for folder in ["val_good", "test_good"]:
    sc, bd, ib, ii = [], [], [], []
    for n in list_images(f"{root}/{folder}"):
        am = anomaly_map(m, load_img(f"{root}/{folder}/{n}").copy(), dev)
        y, x = np.unravel_index(am.argmax(), am.shape)
        sc.append(float(am.max())); bd.append(not inner[y, x])
        ib.append(float(am[~inner].max())); ii.append(float(am[inner].max()))
    out.append(f"{folder}: n={len(sc)} median max {np.median(sc):.4f} | max in {B}px border band: {sum(bd)}/{len(bd)} | median border-only max {np.median(ib):.4f} | median interior-only max {np.median(ii):.4f}")
t = json.load(open(f"{home}/weavesight/results/manahil_rawthreshold_cae_leather.json"))
out.append(f"saved P99 threshold {t['rules']['P99_main']['threshold']:.4f}; saved val median {np.median(t['val_scores']):.4f}, test_good median {np.median(t['test_good_scores']):.4f}")
out.append("POST-HOC DIAGNOSIS ONLY. Not used to change the score rule, thresholds or results.")
txt = "\n".join(out); print(txt)
open(f"{home}/weavesight/results/manahil_leather_diagnosis_cae.txt", "w").write(txt + "\n")

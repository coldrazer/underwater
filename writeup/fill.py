"""Fill paper.tmpl.md with numbers from writeup/out/stats.json and the station list -> paper.md."""
import csv
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
st = json.load(open(os.path.join(HERE, "out/stats.json")))
f2 = lambda x: f"{x:.3f}"  # noqa: E731
ci = lambda t: f"{t[1]:.3f} to {t[2]:.3f}"  # noqa: E731
o, ev, mp = st["overall"], st["events"], st["map"]
met = json.load(open(os.path.join(ROOT, "artifacts/metrics.json")))
v = {
    "N_BG": f"{met['n_background_windows']:,}",
    "N_BGW": f"{ev['n_windows']:,}", "N_SD": f"{st['n_station_days']:,}", "N_MIX": f"{st['n_mixes']:,}",
    "AUC_M": f"{st['auc_presence_model']:.3f}", "AUC_F": f"{st['auc_presence_floor']:.3f}",
    "ZERO_MEAN": f"{st['zero_share_mean_pred_model']:.3f}",
    "EV_CALM": f"{np.mean(ev['ev_decile_mean_model'][:5]):.2f}", "EV_LOUD": f"{ev['ev_decile_mean_model'][9]:.2f}",
    "EVF_CALM": f"{np.mean(ev['ev_decile_mean_floor'][:5]):.2f}", "EVF_LOUD": f"{ev['ev_decile_mean_floor'][9]:.2f}",
}
for k, key in [("M", "oof"), ("F", "floor"), ("C", "const")]:
    v[f"RMSE_{k}"], v[f"RMSE_{k}_CI"], v[f"SC_{k}"] = f2(o[key][0]), ci(o[key]), f2(1 - o[key][0])
fl = mp["flag_frac"]
pick = lambda pre: next(s for s in fl if s.startswith(pre + " "))  # noqa: E731
v["FLAG_DUR"], v["FLAG_STF"], v["FLAG_SAL"], v["FLAG_SEA"] = (f"{fl[pick(p)]:.2f}" for p in ("2", "7", "13", "10"))
bs = ev["by_site"]
for key, pre in [("SAL", "13"), ("STF", "7"), ("SEA", "10")]:
    v[f"{key}_CALM"], v[f"{key}_LOUD"] = f"{bs[pick(pre)]['calm']:.2f}", f"{bs[pick(pre)]['loud']:.2f}"
v["RMSE_RIY"], v["RMSE_STF"] = (f"{st['per_site'][pick(p)]['oof'][0]:.3f}" for p in ("6", "7"))
c = mp["flag_ci"][pick("2")]
v["FLAG_DUR_CI"] = f"{c[0]:.2f} to {c[1]:.2f}"

rows = ["| Station | Lat, lon (deg) | Export period | Windows | RMSE, model / floor |"]
for r in sorted(csv.DictReader(open(os.path.join(ROOT, "data/sa_acoustics/stations.csv"))),
                key=lambda r: int(r["site"].split()[0])):
    s = r["site"]
    coord = f"{float(r['latitude_candidate']):.2f}, {float(r['longitude_candidate']):.2f}"
    if r["latitude_alternative"]:
        coord += " (2 candidates)"
    per = f"{r['first_export_timestamp'][:7]} – {r['last_export_timestamp'][:7]}"
    if s in met["sites"]:
        p = st["per_site"][s]
        rows.append(f"| {r['site_name']} | {coord} | {per} | {met['sites'][s]['windows']:,} | "
                    f"{p['oof'][0]:.3f} / {p['floor'][0]:.3f} |")
    else:
        rows.append(f"| {r['site_name']} | {coord} | {per} | not used | – |")
v["TABLE_STATIONS"] = "\n".join(rows)

s = open(os.path.join(HERE, "paper.tmpl.md")).read()
s = re.sub(r"\{([A-Z_]+)\}", lambda m: v[m.group(1)], s)
open(os.path.join(HERE, "paper.md"), "w").write(s)
print({k: x for k, x in v.items() if k != "TABLE_STATIONS"})

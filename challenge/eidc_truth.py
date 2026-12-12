"""Injected-companion positions of the EIDC ADI datasets, read from the
vector circles of the 'Mask for analysis' panels (Figs. 9-17) of
Cantalloube et al. (2020), arXiv:2101.05080."""
import json
import sys

import pymupdf
pdf = sys.argv[1]
SETS = [("sph1", 160), ("sph2", 160), ("sph3", 160), ("nirc2_1", 321), ("nirc2_2", 321),
        ("nirc2_3", 321), ("lmircam_1", 200), ("lmircam_2", 200), ("lmircam_3", 200)]
doc = pymupdf.open(pdf)
out = {}
for (name, N), page in zip(SETS, range(18, 27)):
    dr = doc[page].get_drawings()
    blue = [d["rect"] for d in dr if d["color"] == (0.0, 0.0, 1.0)]
    panels = [d["rect"] for d in dr if d["fill"] == (1.0, 1.0, 1.0) and 85 < d["rect"].width < 100]
    panel = [p for p in panels if all(p.contains(b) for b in blue)] if blue else panels[-1:]
    panel = panel[0]
    pos = []
    for c in blue:
        cx, cy = (c.x0 + c.x1) / 2, (c.y0 + c.y1) / 2
        pos.append((round((cx - panel.x0) / panel.width * N - 0.5, 2),
                    round((panel.y1 - cy) / panel.height * N - 0.5, 2)))
    out[name] = {"N": N, "xy": pos}
    print(name, N, len(pos), pos)
json.dump(out, open(sys.argv[2], "w"), indent=1)
# Usage: python challenge/eidc_truth.py challenge/2101.05080v1-2.pdf challenge/eidc_truth.json

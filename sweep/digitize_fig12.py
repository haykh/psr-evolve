import sys
import json

import numpy as np
from PIL import Image

X0_PX, X25_PX = 308.0, 1660.0
Y3_PX, Y0_PX = 191.0, 1231.0
FRAME_BOTTOM = 1281


def main(image_file, out_file):
    img = np.asarray(Image.open(image_file).convert("RGB")).astype(int)
    R, G, B = img[..., 0], img[..., 1], img[..., 2]

    px_per_kpc = (X25_PX - X0_PX) / 25.0
    px_per_dec = (Y0_PX - Y3_PX) / 3.0

    masks = {
        "Simulation with the ISM": (R > 200) & (G < 80) & (B < 80),
        "ATNF data": (B > 200) & (R < 80) & (G < 80),
        "Dirson et al. (2022)": (G > 90) & (G < 170) & (R < 60) & (B < 60),
        "Simulation without the ISM": (R < 60) & (G < 60) & (B < 60),
    }
    for m in masks.values():
        m[:470, 990:] = False

    edges = np.arange(0, 25.01, 1.25)
    out = {"bin_edges_kpc": edges.tolist()}

    for name, m in masks.items():
        counts = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            x_lo = int(round(X0_PX + lo * px_per_kpc)) + 6
            x_hi = int(round(X0_PX + hi * px_per_kpc)) - 6
            rows = []
            for x in range(x_lo, x_hi):
                ys = np.where(m[175 : FRAME_BOTTOM - 2, x])[0] + 175
                if len(ys) > 0:
                    rows.append(np.median(ys))
            if len(rows) > 0:
                counts.append(10 ** ((Y0_PX - np.median(rows)) / px_per_dec))
            else:
                counts.append(None)
        out[name] = counts

    with open(out_file, "w") as f:
        json.dump(out, f, indent=1)

    for name, counts in out.items():
        if name != "bin_edges_kpc":
            print(name, [None if c is None else round(c, 1) for c in counts])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

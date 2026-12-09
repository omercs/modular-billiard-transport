"""Band-integrated geometry holdout on two grids with 40, 60 and 80 modes."""
import json

import numpy as np
from scipy.special import roots_legendre

from cusp_band_charge import HIGH, LOW, TIME
from cusp_resolution import CUTOFFS, GRIDS, OUT, profiles


def main():
    results = {}
    orders = (12,20)
    heights,weights = {},{}
    for n in orders:
        z,w = roots_legendre(n)
        heights[n] = float((HIGH+LOW)/2)+float((HIGH-LOW)/2)*z
        weights[n] = w*float((HIGH-LOW)/2)/heights[n]
    for grid,settings in GRIDS.items():
        with np.errstate(divide="ignore",over="ignore",invalid="ignore"):
            maps,_ = profiles(*settings,np.concatenate(list(heights.values())),np.array([float(TIME)]))
        values = {}
        for k in CUTOFFS:
            split = np.split(maps[k,"away"][:,0], [orders[0]])
            estimates = [float(weights[n]@block) for n,block in zip(orders,split)]
            assert max(estimates)-min(estimates) < 1e-12 and all(np.isfinite(estimates))
            values[k] = estimates
        results[grid] = values
    target=json.loads((OUT/"narrow_band_charge.json").read_text())["projected"]
    assert abs(results["fine"][40][-1] - float(target[0])) < 1e-9
    doc=dict(orders=orders,projection_normalization="own retained charge",grids=results,
             protocol="cusp_band_prime_protocol.txt")
    (OUT/"narrow_band_geometry.json").write_text(json.dumps(doc,indent=2)+"\n")
    print(results)


if __name__=="__main__":
    main()

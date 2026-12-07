"""Clustering of the seed-scan triggers: one trigger kept per +-CLUSTER_S, loudest first."""
import numpy as np
CLUSTER_S = 2.0

def tcluster(gps, nxe):
    """Indices kept: greedy loudest-first, drop anything within +-CLUSTER_S of a kept trigger."""
    o = np.argsort(-nxe); kept = []; kg = np.array([], float)
    for i in o:
        g = gps[i]; j = np.searchsorted(kg, g)
        if (j > 0 and g - kg[j - 1] <= CLUSTER_S) or (j < len(kg) and kg[j] - g <= CLUSTER_S): continue
        kept.append(i); kg = np.insert(kg, j, g)
    return np.array(sorted(kept), int)

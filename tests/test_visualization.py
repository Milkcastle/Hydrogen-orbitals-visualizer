import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wavefunction import graphing_2D
from wavefunction.wavefunction import make_psi


def test_2d_slice_not_flipped(monkeypatch):
    """p_z (positive lobe at +z) must show its positive lobe in the upper half of the xz image."""
    monkeypatch.setattr(plt, "show", lambda: None)
    graphing_2D(make_psi(2, 1, 0), resol=0.2, size=8)
    im = plt.gca().figure.axes[0].images[0]
    data = np.asarray(im.get_array())
    lo, hi = im.get_extent()[2:]
    top = data if im.origin == "lower" else data[::-1]   # rows ordered from z = lo to z = hi
    nz = top.shape[0]
    assert hi > lo
    assert top[3 * nz // 4].max() > 0 > top[nz // 4].min()
    plt.close("all")

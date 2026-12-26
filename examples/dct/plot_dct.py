"""Plot one test signal and what the network made of it:

  top:     the signal;
  middle:  the first coefficients of its cosine transform, exact and learned;
  bottom:  the difference between the two, for every coefficient.

Reads the file lcn_dct writes at the end of a run.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DATA = Path(r"C:\HypercubeLCN\Dct\test_signal.csv")
OUT = Path(__file__).with_name("learned_dct.png")
SHOWN = 100  # coefficients in the middle plot; all 1,024 would run together


def main() -> None:
    if not DATA.is_file():
        raise SystemExit(f"missing {DATA} (run lcn_dct first)")
    signal, exact, network = np.loadtxt(DATA, delimiter=",", skiprows=1).T
    error = network - exact
    rmse = np.sqrt(np.mean(error**2))

    fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(10, 8.5))
    top.plot(signal, color="0.25", lw=0.9)
    top.set_title("A random test signal")
    top.set_xlabel("position")

    middle.plot(exact[:SHOWN], color="C3", lw=1.2, label="exact")
    middle.plot(network[:SHOWN], "o", color="C0", ms=3.5, label="network")
    middle.set_title(f"Its cosine transform, first {SHOWN} coefficients")
    middle.set_xlabel("coefficient")
    middle.margins(y=0.2)
    middle.legend(loc="upper right", ncol=2, frameon=False)

    bottom.plot(error, color="C0", lw=0.9)
    bottom.set_title(f"Network minus exact, all coefficients (RMSE {rmse:.4f})")
    bottom.set_xlabel("coefficient")

    for ax in (top, middle, bottom):
        ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT, dpi=140)
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

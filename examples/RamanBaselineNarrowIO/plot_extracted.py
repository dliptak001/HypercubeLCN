"""Plot the Raman extract. Two figures are written:

  1. the spectrum, the ground-truth baseline and the extracted prediction,
     overlaid;
  2. the spectrum with the extracted prediction subtracted.

Which spectra to plot comes from the extract manifest, not a second list.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EXTRACT = Path(r"C:\HypercubeLCN\RamanModels\extracted_narrow")
OUT = Path(__file__).with_name("extracted_baselines_narrowIO.png")
OUT_REMOVED = Path(__file__).with_name("baseline_removed_narrowIO.png")
N = 2048


def load_row(path: Path) -> np.ndarray:
    if not path.is_file():
        raise SystemExit(f"missing {path} (run lcn_raman_extract first)")
    text = path.read_text(encoding="ascii").strip()
    return np.array(text.split(","), dtype=np.float64)


def read_manifest(path: Path) -> tuple[Path, tuple[int, ...]]:
    split = None
    indices: tuple[int, ...] | None = None
    for line in path.read_text(encoding="ascii").splitlines():
        if line.startswith("split="):
            split = Path(line.split("=", 1)[1].strip())
        elif line.startswith("indices="):
            raw = line.split("=", 1)[1].strip()
            if not raw:
                raise SystemExit(f"empty indices= in {path}")
            indices = tuple(int(p) for p in raw.split(","))
    if split is None or indices is None:
        raise SystemExit(f"manifest must have split= and indices= ({path})")
    return split, indices


def load_axis(split: Path, n: int) -> np.ndarray:
    path = split / "xaxis.txt"
    if not path.is_file():
        return np.arange(n, dtype=np.float64)
    x = load_row(path)
    if x.size != n:
        raise SystemExit(f"xaxis length {x.size} != {n}")
    return x


def main() -> None:
    manifest = EXTRACT / "manifest.txt"
    if not manifest.is_file():
        raise SystemExit(f"missing {manifest} (run lcn_raman_extract first)")
    split, indices = read_manifest(manifest)

    first = load_row(split / f"{indices[0]}.data.txt")
    if first.size != N:
        raise SystemExit(f"spectrum length {first.size} != {N}")
    x = load_axis(split, first.size)

    rows = []
    for idx in indices:
        spec = load_row(split / f"{idx}.data.txt")
        base = load_row(split / f"{idx}.label.txt")
        pred = load_row(EXTRACT / f"{idx}.pred.txt")
        if spec.size != x.size or base.size != x.size or pred.size != x.size:
            raise SystemExit(
                f"length mismatch at {idx}: x={x.size} data={spec.size} "
                f"label={base.size} pred={pred.size}"
            )
        rows.append((idx, spec, base, pred))

    split_name = split.name
    x_label = "wavenumber" if (split / "xaxis.txt").is_file() else "bin"

    def new_figure(title: str):
        fig, axes = plt.subplots(
            len(rows), 1, sharex=True, figsize=(10, 2.6 * len(rows))
        )
        if len(rows) == 1:
            axes = [axes]
        fig.suptitle(title)
        return fig, axes

    def finish(fig, axes, out: Path) -> None:
        for ax, (idx, _, _, _) in zip(axes, rows):
            ax.set_ylabel("amplitude")
            ax.set_title(f"{split_name}/{idx}")
            ax.legend(loc="upper right", frameon=False)
            ax.grid(True, alpha=0.25)
        axes[-1].set_xlabel(x_label)
        fig.tight_layout()
        fig.savefig(out, dpi=140)
        plt.close(fig)
        print(f"wrote {out}")

    # 1. Spectrum, true baseline and extract, overlaid.
    fig, axes = new_figure("Raman baseline extract (spectrum + label + pred)")
    for ax, (_, spec, base, pred) in zip(axes, rows):
        ax.plot(x, spec, color="0.25", lw=0.9, label="spectrum")
        ax.plot(x, base, color="C3", lw=1.2, label="baseline")
        ax.plot(x, pred, color="C0", lw=1.2, label="extracted")
    finish(fig, axes, OUT)

    # 2. The spectrum with the extract subtracted.
    fig, axes = new_figure("Raman spectrum with the extracted baseline removed")
    for ax, (_, spec, _, pred) in zip(axes, rows):
        ax.axhline(0.0, color="0.6", lw=0.8)
        ax.plot(x, spec - pred, color="C0", lw=0.9, label="spectrum - extracted")
    finish(fig, axes, OUT_REMOVED)


if __name__ == "__main__":
    main()

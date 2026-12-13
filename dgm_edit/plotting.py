import os
import textwrap

import numpy as np


def image_grid(rows, col_titles, path, row_titles=None, cell=2.2, wrap=28, dpi=150):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_rows, n_cols = len(rows), len(col_titles)
    label_space = 0.9 if row_titles else 0.0
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(cell * n_cols + label_space, cell * n_rows + 0.4),
        squeeze=False,
    )
    for r, row in enumerate(rows):
        for c in range(n_cols):
            ax = axes[r][c]
            image = row[c] if c < len(row) else None
            if image is None:
                image = np.full((512, 512, 3), 255, dtype=np.uint8)
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=8)
        if row_titles:
            axes[r][0].set_ylabel("\n".join(textwrap.wrap(row_titles[r], wrap)), fontsize=6)
    fig.tight_layout(pad=0.3)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path

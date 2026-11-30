# notebooks

Exploratory analysis and figures. Sandbox notebooks for experimenting with components live
in `practice/`.

- `sgp4_truth_breakdown.ipynb`: SGP4's error against truth split into gravity and drag parts,
  by altitude band, solar bin and eccentricity (reads the output of
  `scripts/breakdown_analysis.py`; needs the `viz` dependency group:
  `uv sync --group viz`).

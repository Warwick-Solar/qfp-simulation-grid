# Sample of the QFP simulation grid: runs 0 to 15

| file | content |
|---|---|
| `qfp_grid_batch000_runs00000-00015.tar` | runs 0 to 15 of the grid, one HDF5 file each, with the batch index `index_batch000.json` and the README and scripts that every batch of the grid carries |
| `index.json` | the 16 runs with their parameters, and the design of the grid (method, seed, parameter ranges, the 16 points) |
| `batches.json` | size and SHA-256 checksum of the batch file |
| `make_sample_batch.py` | made the sample from batch 0 of the full grid |

These are the first 16 runs of batch 0 of the full grid; the run files are identical to those in
`qfp_grid_batch000_runs00000-00255.tar` on Harvard Dataverse, so each run records the same numbers (attributes
`grid_number`, `batch_number`, `number_in_batch`). As the first 16 points of the Sobol sequence, they sample the whole
parameter space: each parameter's range, cut into 16 equal intervals in its logarithm, holds one run before rounding.

| run | ρi/ρe | p | w_x/w | w_z/w |
|---|---|---|---|---|
| 0 | 2.04 | 1.64 | 1.42 | 1.18 |
| 1 | 31.3 | 4.14 | 0.862 | 1.53 |
| 2 | 14 | 2.29 | 1.15 | 0.621 |
| 3 | 4.9 | 9.22 | 0.697 | 3.82 |
| 4 | 7.52 | 3.15 | 0.77 | 2.55 |
| 5 | 12.4 | 6.82 | 1.79 | 0.694 |
| 6 | 24.7 | 1.2 | 0.564 | 2.29 |
| 7 | 4.05 | 5.54 | 1.32 | 1.05 |
| 8 | 2.99 | 1.88 | 0.533 | 0.746 |
| 9 | 21 | 8.58 | 1.29 | 2.74 |
| 10 | 9.58 | 1.53 | 0.78 | 0.859 |
| 11 | 7.36 | 3.28 | 1.9 | 1.87 |
| 12 | 5.27 | 1.13 | 1.02 | 1.62 |
| 13 | 17.3 | 4.51 | 0.598 | 1.25 |
| 14 | 35.3 | 2.51 | 1.66 | 3.17 |
| 15 | 2.91 | 6.29 | 0.963 | 0.516 |

From the repository's folder, `qr.load('sample_data', n)` or
`qr.load('sample_data/qfp_grid_batch000_runs00000-00015.tar', n)` reads run n in place, without unpacking, and
`python viewer/qfp_grid_view.py sample_data` shows them all in the viewer. `tar -xf qfp_grid_batch000_runs00000-00015.tar`
unpacks the batch.

Licence: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/.

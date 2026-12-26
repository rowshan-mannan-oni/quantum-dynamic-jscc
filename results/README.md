# Results

Figures and the numbers behind them, one folder per trained model. The tables, interpretation and
caveats are in the [main README](../README.md#preliminary-results).

| Folder | Model |
|---|---|
| [`classical/`](classical/) | Classical reference, trained in a standalone Kaggle notebook and converted |
| [`quantum_policy/`](quantum_policy/) | Quantum policy network, 8 qubits, 2 layers |
| [`quantum_projection/`](quantum_projection/) | Quantum channel-encoder projection, 8 qubits, 4 layers |
| [`quantum_policy_collapsed/`](quantum_policy_collapsed/) | Earlier policy run that collapsed to a constant rate. Kept for reference; superseded by `quantum_policy/` |

| File | Contents |
|---|---|
| `comparison_rate_psnr.png`, `comparison_data.csv` | This model against the classical reference (`quantum_policy/` and `quantum_projection/` only) |
| `fig4_rate_psnr_vs_snr.png`, `fig4_data.csv` | Average rate (CPP) and PSNR against SNR |
| `fig5_attainable_psnr.png`, `fig5_data.csv` | PSNR at each fixed rate, with the adaptive model overlaid |
| `fig6_per_class.png`, `fig6_data.csv` | Rate and PSNR per class at 10 dB SNR |
| `reconstructions.png` | Sample reconstructions at 0, 10 and 20 dB SNR |

Axis ranges and sample images differ between folders, so compare models using the
`comparison_*` files or the CSVs rather than by eye across folders.

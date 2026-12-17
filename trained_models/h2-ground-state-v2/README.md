Source code version used for training:

[GitHub page](https://github.com/sshepar2/many-body-problems/tree/8f3276536edb3928d1e0ba48cf1ccb3af1923ce0) | [Download source](https://github.com/sshepar2/many-body-problems/tree/8f3276536edb3928d1e0ba48cf1ccb3af1923ce0.zip)
 | Commit: `8f3276536edb3928d1e0ba48cf1ccb3af1923ce0`

# Overview

Revisiting the hydrogen molecule with the same approach used for the helium atom. This `h2-ground-state-v2` wave function is a slightly different architecture, and is optimized with much lower sampling, higher learning rate, and many more epochs compared to `h2-ground-state-v1`. Since the sampling was so low (and low electron count), the forward/backward pass would not utilize a GPU effectively, so this optimization was performed using a single CPU.

Calculations were submitted via the [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) and performed on a single CPU runtime. Submission and file retrieval were automated so every checkpoint wave function (6,000+) was not retrieved from the remote colab machine during optimization, only periodic backups. After the main 6,000 epochs, 20 more were performed locally so a few represenative wave function options could be chosen from for final sampling, e.g. those with lowest energy or variance. 

# File Breakdown

```bash
h2-ground-state-v2/
├── README.md
├── metadata.yaml
├── raw_data
│   ├── data-per-epoch
│   └── data-per-run
├── mbp-sample.out
└── wf-h2-06-samples-12of20.pt
```

| File | Contents |
| ---  | ---      |
| `metadata.yaml` | Metadata about simluated system. |
| `data-per-epoch` | Raw space-separated data for each epoch. |
| `data-per-run` | Raw space-separated data for each separate calculation. |
| `mbp-sample.out` | Raw output from final calculation. |
| `wf-h2-06-samples-12of20.pt` | Checkpoint file of final wave function. |

Torch version, threads, and precision are also viewable in `mbp-sample.out` but are included below.

- Torch: 2.14.1
- CPU: Intel(R) Xeon(R) CPU @ 2.20 GHz
- Cores: 1
- Torch Threads: 1
- Tensor Precision: torch.float32

# H₂ Ground State - v2

To parse the checkpoint file `wf-h2-06-samples-12of20.pt` use the `check.py` script along with `--model` and `--parameters` for higher level of detail.

```bash
uv run scripts/check.py --model --parameters wf-h2-06-samples-12of20.pt
```

## Calculated Quantities

| Quantity | Value |
|---|---:|
| Energy | -1.17428(3) Ha\* |
| ΔE vs Ref.\*\* (-1.17447593 Ha) | +0.20 mHa |
| Kinetic energy (T) | 1.169(2) Ha |
| Potential energy (V) | -2.344(2) Ha |
| Virial ratio (R) | 1.002\*\*\* |
| Local energy variance | 0.00123 Ha² |
###### \* SEM actually calculated using block averages.<br>\*\* [Sims (2006)].<br>\*\*\* $R = -V/(2T)$. At equilibrium geometry, require $R=1$.

## Wave Function

- 1 determinants (spin decomposed)
- first order jastrows (electron-nucleus and electron-electron), with a Padé term
- coordinates are rescaled for stability when evaluating jastrows
- nodeless exponential envelopes on orbitals with cusps replaced by smooth, zero-slope functions (jastrow-enforced cusp conditions are maintained)
- one orbital optimized per spin channel (tied orbitals)
- Hidden dimensions: `(32,32) × 3`
- FP32
- Total Parameters: 12,620
  - Feature layer: 2
  - Linear layers: 12,576
  - Orbtals + Envelopes: 39
  - Jastrow (electron-nucleus): 1
  - Jastrow (electron-electron): 2

## Monte Carlo Details

### Optimization

- 6 (+1 short) calculations run on single CPU
- 6,016 epochs total
- Optimizer: Adam (no scheduler)
- Learning Rate: 0.01
- Walkers: 4,096
- Burn-in: 200, 100 (first epoch, after)
- Metropolis Step: 0.30 a.u.
- Block size: 1
- Blocks: 1
- Acceptance: 0.4-0.6

### Final Sampling

- Walkers: 4,096
- Block Size: 32
- Blocks: 64
- Burn-in: 300

# References

J. S. Sims and S. A. Hagstrom, J. Chem. Phys. **124**, 094101 (2006). *High precision variational calculations for the Born-Oppenheimer energies of the ground state of the hydrogen molecule*.

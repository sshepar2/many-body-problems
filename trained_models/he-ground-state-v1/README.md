Source code version used for training:

[GitHub page](https://github.com/sshepar2/many-body-problems/tree/8f3276536edb3928d1e0ba48cf1ccb3af1923ce0) | [Download source](https://github.com/sshepar2/many-body-problems/tree/8f3276536edb3928d1e0ba48cf1ccb3af1923ce0.zip)
 | Commit: `8f3276536edb3928d1e0ba48cf1ccb3af1923ce0`

# Overview

At this point in time even more complicated and larger parameter wave functions in `mbp` were not displaying low enough energies compared to simpler wave functions reported elsewhere. The following reveals the issue was learning rate, unnecessarily large sampling, and thus too few optimization steps.

This calculation mimics the optimization choices used in a blog post [Koker (2025)] (see References section) to compare how the general `mbp` wave function, sampling functions, and optimizer of the `mbp` code behave. For similar optimization conditions, the final energy agrees with said result. A different wave function is used by Koker however:

$$
\psi(\mathbf{x}_1,\mathbf{x}_2) = e^{-2(|\mathbf{r}_1|+|\mathbf{r}_2|)} \times \text{MLP}(|\mathbf{r}_1|,|\mathbf{r}_2|,|\mathbf{r}_1-\mathbf{r}_2|,\mathbf{r}_1,\mathbf{r}_2)
$$

This form was implemented in `mbp` and tested separately (not a permanent part of the library) and showed similar optimization behavior, i.e. reached the same energies. Due to it's simpler form the optimization was noticeably faster, the general wave function form used in `mbp` being slower by perhaps a factor of two, although Exact optimization time was not tracked. The form used in Koker is less general (since this was not the main concern of the investigation) with no guarantee that cusp conditions are satisfied at any given epoch.

# File Breakdown

```bash
he-ground-state-v2/
├── README.md
├── metadata.yaml
├── raw_data
│   ├── data-per-epoch
│   ├── data-per-run
├── mbp-sample.out
└── wf-he-1-1-1_04-997.pt
```

| File | Contents |
| ---  | ---      |
| `metadata.yaml` | Metadata about simluated system. |
| `data-per-epoch`| Raw space-separated data for each epoch. |
| `data-per-run` | Raw space-separated data for each separate calculation. |
| `mbp-sample.out` | Raw output from final large sampling of the wave function. |
| `wf-he-1-1-1_04-997.pt` | Checkpoint file of final wave function. |

The information on versions used below can also found at the start of `mbp-sample.out`. Note that CPU was forced as the device despite CUDA being shown as available.

- Torch: 2.13.0
- CPU: Intel(R) Core(TM) i7-10750H @ 2.60 GHz
- Cores: 6
- Torch Threads: 6
- Tensor Precision: torch.float32

# He Ground State - v1

To parse the checkpoint file `wf-he-1-1-1_04-997.pt` use the `check.py` script along with `--model` and `--parameters` for higher level of detail.

```bash
uv run scripts/check.py --model --parameters wf-he-1-1-1_04-997.pt
```

## Calculated Quantities

| Quantity | Value |
|---|---:|
| Energy | -2.90368(3) Ha\* |
| ΔE vs Ref (-2.90372 Ha) | +0.04 mHa |
| Kinetic energy (T) | 2.910(5) Ha |
| Potential energy (V) | -5.810(5) Ha |
| Virial ratio (R) | 0.9995\*\* |
| Local energy variance | 0.00195 Ha² |
###### \* SEM actually calculated using block averages.<br>\*\* $R = -V/(2T)$. At equilibrium geometry, require $R=1$.

## Wave Function

- distance features are smoothed to maintain jastrow-enforced cusp conditions
- 1 determinants (spin decomposed)
- first order jastrows (electron-nucleus and electron-electron), with a Padé term
- coordinates are rescaled for stability when evaluating jastrows
- nodeless exponential envelopes on orbitals with cusps replaced by smooth, zero-slope functions (jastrow-enforced cusp conditions are maintained)
- one orbital optimized per spin pair (tied orbitals)
- Hidden dimensions: `(32,32) × 3`
- FP32
- Total Parameters: 12,233
  - Feature layer: 2
  - Linear layers: 12,192
  - Orbtals + Envelopes: 36
  - Jastrow (electron-nucleus): 1
  - Jastrow (electron-electron): 2

## Monte Carlo Details

### Optimization

- 4 calculations run on a single CPU
- 3997 epochs total
- Optimizer: Adam (no scheduler)
- Learning Rate: 0.01
- Walkers: 4,096
- Burn-in: 100, 50 (first epoch, after)
- Metropolis step: 0.20 a.u.
- Block size: 1
- Blocks: 1
- Acceptance: 0.4-0.6

### Final Sampling

- Walkers: 4,096
- Block size: 32
- Blocks: 64
- Burn-in: 300

# References

Koker, T. (2025). *Loss Landscapes of Neural Network Wavefunctions*. [Research blog post](https://teddykoker.com/2025/12/loss-landscape-nn-wavefunction/). [Source code](https://github.com/teddykoker/vmc-jax). 

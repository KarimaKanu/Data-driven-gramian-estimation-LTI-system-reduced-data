# Data-driven Gramians from n experiments 

This project estimates the controllability Gramian, the observability Gramian and the input that maximizes the Gramian trace, using the data of only n experiments plus random probe vectors. It then uses the Gramians for balanced truncation of the CD player model (n = 120) and validates the reduced model.

## Idea in brief

1. Run n experiments from linearly independent initial states `E0` (n x n). Record their endpoints `E_h = E(h)` and their trajectories `E(t_k)` over `[0, h]`.
2. Recover the state-transition matrix from data: `M = E_h / E0 = e^{Ah}`.
3. Choose many extra probe vectors `x_i1` (random). They need no experiments: `x_i1 = E0 * a_i` with `a_i = E0 \ x_i1`, so `e^{At} x_i1 = E(t) * a_i`.
4. Each starting vector gives one linear equation in the Gramian entries. Stack them: `D * rvec(G) = d`.
   - `D` row = `lvec(x(h)) - lvec(x(0))`, built from `M`.
   - `d` entry = minus the integral of the energy along the trajectory (trapezoid rule over the sampled data).
5. Solve `D \ d` and unpack `rvec` into the symmetric Gramian.

`A` is used only to simulation (`expm`) and to compute the ground truth. It is not used in `M`, `D`, or the CD player `d`.

## Requirements

- MATLAB R2020a or newer (uses `exportgraphics`, `sgtitle`, `xline`).
- Control System Toolbox (`lyap`, `ss`, `bode`, `step`, `norm(sys,'inf')`).
- `CDplayer.mat` containing `A`, `B`, `C` (n = 120, 2 inputs, 2 outputs).
- Memory: with the default `q = 3*nv = 21780` and `nv = 7260`, the matrix `D` is 21780 x 7260 (about 1.3 GB), and a few copies exist during the solve. Plan for several GB of RAM, or lower `q_factor` (for example 2) at the top of the script.

## Step 0: load the system

Put `CDplayer.mat` somewhere and set its path in each CD player script. The scripts currently use:

```matlab
S = load('/CDplayer.mat', ...);
```

## Run order
 1.  `text5X5_nData_controllability_Gramian.m` | 5-state controllability Gramian, estimated vs true ;
 2.  `test5X5_nData_observability_Gramian.m` | 5-state observability Gramian; 
 3.  `ControllabilityGramianUsing_N_data.m` | CD player controllability Gramian,
 4.  `ObservabilityGramianUsing_N_Data.m` | CD player observability Gramian and 1 column input to maximiza the controllabilty Gramian 
 5.  `n_data_balanced_trucation.m` | Balanced truncation with the data-driven `Wc = X_est`, `Wo = Wo_est`
 6.  `n_data_validate_reduction.m` | Full vs reduced model: Enns bound vs actual H-infinity error, step and Bode plots `validation_step_response.fig`, `validation_bode.fig`, `validation_result.mat` |

Other files:
- `controllability_noise_test.m` Controllability Gramian with added noise to 6 levels 
- `observability_noise_test_cd_player.m` Observability Gramian with added noise to 6 levels 
- `testMatrix_5X5_ForExampleGraphGeneration.m` graph genaration of the test 5-stste matrix to show how the data will b taken without simulation



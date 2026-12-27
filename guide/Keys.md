# Curve keys in the examples

[README](../README.md) · [Run the examples](Walkthrough.md) · [Read the fields](API.md#read-a-curve)

Each table lists the exact keys of the compact parent for one nine-draw request. Look up a key under `saved.values`. Use its own ordered `x`, `estimate`, `retained`, `status`, `se` and `se_status`. The tables group keys by axis and units. Availability can vary across slots and a change of selection can change the keys. The two-doublet example instead uses the [complete spectrum](Closed.md#spectral-power).

## Spectra

[spectra.py](examples/spectra.py) · 4 curves

| Axis | Units | Slots | Keys |
|---|---|---:|---|
| `1/E` | `1` | 4 | `connected`, `ordinary`, `ordinary_spread`, `plugin` |

## States

[states.py](examples/states.py) · 45 curves

| Axis | Units | Slots | Keys |
|---|---|---:|---|
| `1/E` | `1` | 4 | `contrast`, `deficit`, `distance`, `distinct_purity`, `entropy` |
| `1/E` | `1` | 4 | `hs`, `hs_baseline`, `hs_excess`, `hs_normalized`, `hs_ratio` |
| `1/E` | `1` | 4 | `hs_scaled_excess`, `kl`, `kl_baseline`, `kl_excess`, `kl_normalized` |
| `1/E` | `1` | 4 | `kl_ratio`, `kl_scaled_excess`, `max_norm_error`, `mean_row_entropy`, `mean_row_purity` |
| `1/E` | `1` | 4 | `phase_per_relative_epsilon`, `populations_0`, `populations_1`, `populations_2`, `populations_3` |
| `1/E` | `1` | 4 | `populations_spread_0`, `populations_spread_1`, `populations_spread_2`, `populations_spread_3`, `power` |
| `1/E` | `1` | 4 | `power_spread`, `predicted_survival`, `prediction_0`, `prediction_1`, `prediction_2` |
| `1/E` | `1` | 4 | `prediction_3`, `purity`, `redistribution_0`, `redistribution_1`, `redistribution_2` |
| `1/E` | `1` | 4 | `redistribution_3`, `residual_times_time`, `survival`, `survival_spread` |
| `ordered pair` | `1` | 2 | `delta_survival` |

## Widths

[widths.py](examples/widths.py) · 5 curves

| Axis | Units | Slots | Keys |
|---|---|---:|---|
| `1` | `1` | 5 | `counts`, `density` |
| `selection` | `E` | 1 | `mean`, `mean_spread`, `scale` |

## Resonances

[resonances.py](examples/resonances.py) · 30 curves

| Axis | Units | Slots | Keys |
|---|---|---:|---|
| `1/E` | `1` | 4 | `opening0_centers_connected`, `opening0_centers_connected_difference`, `opening0_centers_deficit`, `opening0_centers_ordinary`, `opening0_centers_ordinary_difference` |
| `1/E` | `1` | 4 | `opening0_centers_ordinary_spread`, `opening0_centers_plugin`, `opening0_contrast`, `opening0_poles_connected`, `opening0_poles_connected_difference` |
| `1/E` | `1` | 4 | `opening0_poles_deficit`, `opening0_poles_ordinary`, `opening0_poles_ordinary_difference`, `opening0_poles_ordinary_spread`, `opening0_poles_plugin` |
| `1/E` | `1` | 4 | `opening1_centers_connected`, `opening1_centers_connected_difference`, `opening1_centers_deficit`, `opening1_centers_ordinary`, `opening1_centers_ordinary_difference` |
| `1/E` | `1` | 4 | `opening1_centers_ordinary_spread`, `opening1_centers_plugin`, `opening1_contrast`, `opening1_poles_connected`, `opening1_poles_connected_difference` |
| `1/E` | `1` | 4 | `opening1_poles_deficit`, `opening1_poles_ordinary`, `opening1_poles_ordinary_difference`, `opening1_poles_ordinary_spread`, `opening1_poles_plugin` |

## Transmission

[transmission.py](examples/transmission.py) · 68 curves

| Axis | Units | Slots | Keys |
|---|---|---:|---|
| `energy (E)` | `1` | 3 | `delta_T_0`, `delta_T_1`, `delta_T_2`, `delta_T_plugin_0`, `delta_T_plugin_1` |
| `energy (E)` | `1` | 3 | `delta_T_plugin_2`, `delta_sum_T`, `delta_sum_T_plugin`, `m0_T_0`, `m0_T_1` |
| `energy (E)` | `1` | 3 | `m0_T_2`, `m0_T_plugin_0`, `m0_T_plugin_1`, `m0_T_plugin_2`, `m0_mean_0_imag` |
| `energy (E)` | `1` | 3 | `m0_mean_0_real`, `m0_mean_1_imag`, `m0_mean_1_real`, `m0_mean_2_imag`, `m0_mean_2_real` |
| `energy (E)` | `1` | 3 | `m0_mean_sd_0_imag`, `m0_mean_sd_0_real`, `m0_mean_sd_1_imag`, `m0_mean_sd_1_real`, `m0_mean_sd_2_imag` |
| `energy (E)` | `1` | 3 | `m0_mean_sd_2_real`, `m0_sum_T`, `m0_sum_T_plugin`, `m1_T_0`, `m1_T_1` |
| `energy (E)` | `1` | 3 | `m1_T_2`, `m1_T_plugin_0`, `m1_T_plugin_1`, `m1_T_plugin_2`, `m1_mean_0_imag` |
| `energy (E)` | `1` | 3 | `m1_mean_0_real`, `m1_mean_1_imag`, `m1_mean_1_real`, `m1_mean_2_imag`, `m1_mean_2_real` |
| `energy (E)` | `1` | 3 | `m1_mean_sd_0_imag`, `m1_mean_sd_0_real`, `m1_mean_sd_1_imag`, `m1_mean_sd_1_real`, `m1_mean_sd_2_imag` |
| `energy (E)` | `1` | 3 | `m1_mean_sd_2_real`, `m1_sum_T`, `m1_sum_T_plugin` |
| `energy (E)` | `spacings` | 3 | `delta_escape`, `delta_escape_plugin`, `m0_escape`, `m0_escape_plugin`, `m1_escape` |
| `energy (E)` | `spacings` | 3 | `m1_escape_plugin` |
| `energy (E)` | `E` | 3 | `delta_width`, `delta_width_plugin`, `m0_width`, `m0_width_plugin`, `m1_width` |
| `energy (E)` | `E` | 3 | `m1_width_plugin`, `spacing` |
| `energy (E)` | `1/E` | 3 | `density` |
| `energy (E)` | `rad` | 3 | `m0_phase_0`, `m0_phase_1`, `m0_phase_2`, `m1_phase_0`, `m1_phase_1` |
| `energy (E)` | `rad` | 3 | `m1_phase_2` |

## Correlations

[correlations.py](examples/correlations.py) · 34 curves

| Axis | Units | Slots | Keys |
|---|---|---:|---|
| `gap (energy)` | `1` | 3 | `m0_anomalous_0_imag`, `m0_anomalous_0_real`, `m0_anomalous_plugin_0_imag`, `m0_anomalous_plugin_0_real`, `m0_anomalous_plugin_real_imag_covariance_0` |
| `gap (energy)` | `1` | 3 | `m0_anomalous_real_imag_covariance_0`, `m0_four_0`, `m0_gaussian_0`, `m0_gaussian_plugin_0`, `m0_intensity_0` |
| `gap (energy)` | `1` | 3 | `m0_mean_x_0_imag`, `m0_mean_x_0_real`, `m0_mean_y_0_imag`, `m0_mean_y_0_real`, `m0_normal_0_imag` |
| `gap (energy)` | `1` | 3 | `m0_normal_0_real`, `m0_normal_plugin_0_imag`, `m0_normal_plugin_0_real`, `m0_normal_plugin_real_imag_covariance_0`, `m0_real_imag_covariance_0` |
| `gap (energy)` | `1` | 3 | `m0_residual_0`, `m0_residual_bias_0`, `m0_residual_plugin_0`, `m0_sd_x_imag_0`, `m0_sd_x_real_0` |
| `gap (energy)` | `1` | 3 | `m0_sd_y_imag_0`, `m0_sd_y_real_0`, `m0_two_0` |
| `multiplier` | `1` | 1 | `mean_0_imag`, `mean_0_real`, `mean_1_imag`, `mean_1_real`, `variance_0` |
| `multiplier` | `1` | 1 | `variance_1` |

## Enhancement

[enhancement.py](examples/enhancement.py) · 53 curves

| Axis | Units | Slots | Keys |
|---|---|---:|---|
| `multiplier` | `1` | 2 | `F_0`, `F_1`, `T_0`, `T_1`, `T_2` |
| `multiplier` | `1` | 2 | `T_plugin_0`, `T_plugin_1`, `T_plugin_2`, `bias_0`, `bias_1` |
| `multiplier` | `1` | 2 | `denominator_0`, `denominator_1`, `influential_group_0`, `influential_group_1`, `largest_fraction_0` |
| `multiplier` | `1` | 2 | `largest_fraction_1`, `mean_0_imag`, `mean_0_real`, `mean_1_imag`, `mean_1_real` |
| `multiplier` | `1` | 2 | `mean_2_imag`, `mean_2_real`, `mean_3_imag`, `mean_3_real`, `mean_4_imag` |
| `multiplier` | `1` | 2 | `mean_4_real`, `mean_T`, `mean_T_covariance_0`, `mean_T_covariance_1`, `mean_T_plugin` |
| `multiplier` | `1` | 2 | `mean_T_plugin_covariance_0`, `mean_T_plugin_covariance_1`, `minimum_denominator_0`, `minimum_denominator_1`, `plugin_0` |
| `multiplier` | `1` | 2 | `plugin_1`, `sum_T`, `sum_T_plugin`, `variance_0`, `variance_1` |
| `multiplier` | `1` | 2 | `variance_2`, `variance_3`, `variance_4`, `variance_a_0`, `variance_a_1` |
| `multiplier` | `1` | 2 | `variance_b_0`, `variance_b_1` |
| `gap (energy)` | `1` | 1 | `difference_0`, `difference_1`, `difference_plugin_0`, `difference_plugin_1` |
| `multiplier` | `E` | 2 | `width`, `width_plugin` |

## Delays

[delays.py](examples/delays.py) · 2 curves

| Axis | Units | Slots | Keys |
|---|---|---:|---|
| `energy (E)` | `1/E` | 3 | `m0_mean`, `m0_mean_spread` |

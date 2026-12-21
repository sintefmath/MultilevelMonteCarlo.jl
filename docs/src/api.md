# API Reference

## MLMC Estimation

```@docs
mlmc_estimate
mlmc_estimate_adaptive
mc_estimate_adaptive
mlmc_estimate_vector_qoi
evaluate_monte_carlo
evaluate_monte_carlo_vector_qoi
```

## MLMC Results

```@docs
MLMCResult
new_cost
level_costs
level_variances
SampleStore
LevelRecord
assign_samples
nested_samples
store_cost
regression_weights
```

## Level Selection

```@docs
LevelProbe
probe_levels
probe_levels!
activate_levels!
hierarchy_statistics
rank_hierarchies
best_hierarchy
hierarchy_levels
mlmc_result
probe_cost
save_probe
load_probe
```

## Sample Allocation

```@docs
variance_per_level
optimal_samples_per_level
```

## Sample Collection & Storage

```@docs
MLMCSamples
mlmc_sample
mlmc_estimate_from_samples
read_mlmc_samples_netcdf
```

## PDF & CDF Estimation

```@docs
estimate_pdf_mlmc_kernel_density
estimate_cdf_mlmc_kernel_density
estimate_pdf_maxent
estimate_cdf_maxent
```

## 2-D PDF & CDF Estimation

```@docs
estimate_pdf_mlmc_kernel_density_2d
estimate_cdf_mlmc_kernel_density_2d
estimate_pdf_maxent_2d
estimate_cdf_maxent_2d
```

## Rank Histograms

```@docs
ml_gregory_resample
rank_histogram_gregory
rank_histogram_cdf
```

## Multivariate Rank Histogram

```@docs
estimate_cdf_multivariate_mlmc_kernel_density
ml_bootstrap_resample_multivariate
multivariate_rank_histogram
```

## Online Statistics (Internals)

```@docs
MultilevelMonteCarlo.OnlineAccumulator
MultilevelMonteCarlo.update!
MultilevelMonteCarlo.get_variance
Base.merge(::MultilevelMonteCarlo.OnlineAccumulator, ::MultilevelMonteCarlo.OnlineAccumulator)
MultilevelMonteCarlo.merge!
MultilevelMonteCarlo.accumulate_samples
MultilevelMonteCarlo.accumulate_samples!
MultilevelMonteCarlo.accumulate_vector_samples
MultilevelMonteCarlo.accumulate_vector_samples!
MultilevelMonteCarlo.default_variance_qoi
MultilevelMonteCarlo.legendre_polynomials
```

## Sample Store (Internals)

```@docs
MultilevelMonteCarlo.add_sample!
MultilevelMonteCarlo.record!
```

## Progress Output (Internals)

```@docs
MultilevelMonteCarlo.mlmc_level_qoi_and_variance
MultilevelMonteCarlo.mlmc_print_iteration_start
MultilevelMonteCarlo.mlmc_print_iteration_summary
MultilevelMonteCarlo.mlmc_print_final_statistics
MultilevelMonteCarlo.flush_output
```

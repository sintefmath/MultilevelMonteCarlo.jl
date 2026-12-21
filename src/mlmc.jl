#= ── Online statistics accumulator (Welford / Chan) ─────────────────────── =#

"""
    OnlineAccumulator()

Welford's online accumulator for computing running mean and variance in a
single pass without storing individual samples.

Two accumulators can be combined with `merge` (Chan's parallel algorithm),
making this safe for threaded use with per-thread instances.
"""
mutable struct OnlineAccumulator
    n::Int
    mean::Float64
    M2::Float64          # running sum of squared deviations from the mean
end

OnlineAccumulator() = OnlineAccumulator(0, 0.0, 0.0)

"""Update the accumulator with a new observation (Welford's algorithm)."""
function update!(acc::OnlineAccumulator, x::Real)
    acc.n += 1
    delta = x - acc.mean
    acc.mean += delta / acc.n
    acc.M2 += delta * (x - acc.mean)
    return acc
end

"""Return the sample variance, or `0.0` if fewer than 2 observations."""
function get_variance(acc::OnlineAccumulator)
    acc.n < 2 && return 0.0
    return acc.M2 / (acc.n - 1)
end

get_mean(acc::OnlineAccumulator) = acc.mean
get_count(acc::OnlineAccumulator) = acc.n

"""Merge two accumulators using Chan's parallel algorithm."""
function Base.merge(a::OnlineAccumulator, b::OnlineAccumulator)
    n = a.n + b.n
    n == 0 && return OnlineAccumulator()
    delta = b.mean - a.mean
    combined_mean = (a.n * a.mean + b.n * b.mean) / n
    combined_M2 = a.M2 + b.M2 + delta^2 * a.n * b.n / n
    return OnlineAccumulator(n, combined_mean, combined_M2)
end

"""Merge `src` into `dest` in-place."""
function merge!(dest::OnlineAccumulator, src::OnlineAccumulator)
    m = merge(dest, src)
    dest.n = m.n; dest.mean = m.mean; dest.M2 = m.M2
    return dest
end

#= ── MLMC result ───────────────────────────────────────────────────────── =#

"""
    MLMCResult

State and outcome of a Monte Carlo or MLMC estimator (Monte Carlo is the
one-level case). Returned by [`mlmc_estimate_adaptive`](@ref),
[`mc_estimate_adaptive`](@ref) and, for the samples of a level probe,
[`mlmc_result`](@ref).

Any result can be the `warm_start` of `mlmc_estimate_adaptive` or
`mc_estimate_adaptive`, and of [`probe_levels`](@ref), if it keeps its samples
(`store`): the stored evaluations of the levels are matched by name and reused.
A result kept with `keep_samples = false` holds only the accumulators and can
only be continued on the same levels.

Fields:
- `names`: level names, coarsest first.
- `estimates`, `rmse`: per QoI the estimate and its estimated RMSE
  `√(Σ_l V_l / N_l)` (statistical error only, no bias; with `nested` samples
  the covariances of the levels are included).
- `samples`: samples per level.
- `accs`: per level the accumulators of the QoIs (level 1) or QoI corrections
  (levels 2+), followed by that of the `variance_qoi`.
- `cost_accs`: per level the accumulator of the cost of one sample (both
  levels of a correction; with `nested` samples, of the level alone); may hold
  more observations than `samples`, e.g. all probe samples.
- `cost`: total cost behind the result, everything it was started from
  included, e.g. the whole level probe; `warm_start_cost` is the part spent
  before this run, so `cost - warm_start_cost` ([`new_cost`](@ref)) is the cost
  of the evaluations this run added.
- `tolerance`, `converged`, `iterations`: of the run (`NaN`, `false`, `0` for
  a result that was not run).
- `store`: the [`SampleStore`](@ref) with the samples and the evaluations of
  the levels on them, or `nothing`; `level_samples[l]` are the samples of
  level `l` in the store.
- `weights[l][j]`: weight of level `l` for QoI `j` (the variance QoI last).
  The estimate is `E[Q_top] = w_1 E[Q_1] + Σ_{l≥2} E[w_l Q_l - w_{l-1} Q_{l-1}]`,
  unbiased for any weights with `w_top = 1`. Plain MLMC has all weights 1;
  scaled corrections (control variates, as in multifidelity Monte Carlo) use
  [`regression_weights`](@ref), which make the corrections small when a level
  is strongly correlated with the one above but has another spread.
- `nested`: whether the levels share samples. Without, each sample serves one
  level and the levels are independent (classical MLMC). With nested samples
  level `l` uses every sample with evaluations of levels `1:l`, so the samples of
  a level are also samples of all the levels below it: an evaluation is never
  left unused, e.g. the coarse evaluation of a correction also enters the
  coarsest level. The estimate is the same telescoping sum, now of dependent
  terms; this is multifidelity Monte Carlo (Peherstorfer, Willcox and
  Gunzburger 2016) when the weights are the [`regression_weights`](@ref).
"""
struct MLMCResult
    names::Vector{String}
    estimates::Vector{Float64}
    rmse::Vector{Float64}
    samples::Vector{Int}
    accs::Vector{Vector{OnlineAccumulator}}
    cost_accs::Vector{OnlineAccumulator}
    cost::Float64
    warm_start_cost::Float64
    tolerance::Float64
    converged::Bool
    iterations::Int
    store::Union{Nothing, SampleStore}
    level_samples::Vector{Vector{Int}}
    weights::Vector{Vector{Float64}}
    nested::Bool
end

function MLMCResult(names, accs, cost_accs; cost::Real, warm_start_cost::Real = 0.0,
        tolerance::Real = NaN, converged::Bool = false, iterations::Int = 0,
        store::Union{Nothing, SampleStore} = nothing, level_samples = [Int[] for _ in accs],
        weights = [ones(length(a)) for a in accs], nested::Bool = false)
    L = length(accs)
    nq = length(accs[1]) - 1
    samples = [get_count(accs[l][end]) for l in 1:L]
    estimates = [sum(get_mean(accs[l][j]) for l in 1:L) for j in 1:nq]
    w = [collect(Float64, x) for x in weights]
    rmse = if nested && L > 1
        isnothing(store) && throw(ArgumentError("nested samples need the sample store"))
        names_s = collect(String, names)
        [sqrt(max(nested_variance(nested_coefficients(store, names_s, level_samples, j, nq; weights = w), samples), 0.0))
         for j in 1:nq]
    else
        [sqrt(sum(samples[l] > 0 ? get_variance(accs[l][j]) / samples[l] : 0.0 for l in 1:L)) for j in 1:nq]
    end
    return MLMCResult(collect(String, names), estimates, rmse, samples, accs, cost_accs, Float64(cost),
        Float64(warm_start_cost), Float64(tolerance), converged, iterations, store, level_samples, w, nested)
end

# Accumulators of the hierarchy `names` from the stored samples of each level,
# and cost accumulators from every stored sample with the evaluations a level
# needs (with `nested`, of the level alone on every sample it was evaluated on)
function level_accumulators(store::SampleStore, names, level_samples, n_qois; variance_qoi = nothing, weights = nothing,
        nested::Bool = false)
    L = length(names)
    accs = [[OnlineAccumulator() for _ in 1:(n_qois + 1)] for _ in 1:L]
    for l in 1:L, s in level_samples[l]
        for j in 1:n_qois
            update!(accs[l][j], correction_value(store, names, l, s, j, weights))
        end
        update!(accs[l][n_qois + 1], correction_vq_value(store, names, l, s, variance_qoi, weights))
    end
    cost_accs = [OnlineAccumulator() for _ in 1:L]
    for l in 1:L, s in evaluated_samples(store, names[l])
        if nested
            update!(cost_accs[l], sample_cost(store, names[l], s))
        elseif serves_level(store, names, l, s)
            update!(cost_accs[l], pair_cost(store, names, l, s))
        end
    end
    return accs, cost_accs
end

"""
    MLMCResult(store, names; split = :equal, variance_qoi = nothing, cost = store_cost(store), weights = nothing,
               nested = false)

The estimator on the hierarchy `names` that the samples in `store` give, without
new evaluations (see [`assign_samples`](@ref), or [`nested_samples`](@ref) with
`nested = true`, where `split` is not used). Its cost is that of the whole
store by default. `weights` are the level weights (default all 1, plain MLMC;
see [`regression_weights`](@ref)).
"""
function MLMCResult(store::SampleStore, names; split::Symbol = :equal, variance_qoi = nothing,
        cost::Real = store_cost(store), weights = nothing, nested::Bool = false)
    names = collect(String, string.(names))
    level_samples, _ = nested ? nested_samples(store, names) : assign_samples(store, names; split, variance_qoi, weights)
    first_name = findfirst(n -> !isempty(evaluated_samples(store, n)), names)
    isnothing(first_name) && throw(ArgumentError("no stored evaluations of the levels $names"))
    n_qois = length(store.records[names[first_name]].values[1])
    accs, cost_accs = level_accumulators(store, names, level_samples, n_qois; variance_qoi, weights, nested)
    w = isnothing(weights) ? [ones(n_qois + 1) for _ in names] : weights
    return MLMCResult(names, accs, cost_accs; cost, store, level_samples, weights = w, nested)
end

"""
    new_cost(result::MLMCResult)

Cost of the samples the run behind `result` added: `result.cost - result.warm_start_cost`.
"""
new_cost(r::MLMCResult) = r.cost - r.warm_start_cost

"""Mean cost of one sample per level (both levels of a correction; the level alone with nested samples)."""
level_costs(r::MLMCResult) = [get_count(a) > 0 ? get_mean(a) : NaN for a in r.cost_accs]

"""Variance of the `variance_qoi` (level 1) or its correction (levels 2+) per level."""
level_variances(r::MLMCResult) = [get_variance(a[end]) for a in r.accs]

function Base.show(io::IO, ::MIME"text/plain", r::MLMCResult)
    L = length(r.names)
    status = r.iterations == 0 ? "from earlier samples, not run" :
             (r.converged ? "converged" : "not converged") * " after $(r.iterations) iterations, tolerance $(round(r.tolerance, sigdigits = 3))"
    kind = L == 1 ? "Monte Carlo" : "$L levels"
    kept = isnothing(r.store) ? "accumulators only" : "$(length(r.store)) stored samples"
    scaled = all(x -> all(==(1), x), r.weights) ? "" : ", scaled corrections"
    nested = r.nested && L > 1 ? ", nested samples" : ""
    println(io, "MLMCResult: $kind, $status, $kept$scaled$nested")
    C = level_costs(r)
    V = level_variances(r)
    rows = Matrix{Any}(undef, L, 5)
    for l in 1:L
        rows[l, :] = Any[l, r.names[l], r.samples[l], round(C[l], sigdigits = 4), round(V[l], sigdigits = 4)]
    end
    PrettyTables.pretty_table(io, rows; column_labels = ["Level", "Name", "Samples", "Cost/sample", "Variance"],
        alignment = :l, fit_table_in_display_horizontally = false, fit_table_in_display_vertically = false)
    println(io, "Cost: total $(round(r.cost, sigdigits = 5)) = warm start $(round(r.warm_start_cost, sigdigits = 5))",
        " + new $(round(new_cost(r), sigdigits = 5))")
    rows = Matrix{Any}(undef, length(r.estimates), 3)
    for j in eachindex(r.estimates)
        rows[j, :] = Any[j, round(r.estimates[j], sigdigits = 6), round(r.rmse[j], sigdigits = 3)]
    end
    PrettyTables.pretty_table(io, rows; column_labels = ["QoI", "Estimate", "RMSE"],
        alignment = :l, fit_table_in_display_horizontally = false, fit_table_in_display_vertically = false)
end

Base.show(io::IO, r::MLMCResult) = print(io, "MLMCResult($(length(r.names)) levels, estimates $(round.(r.estimates, sigdigits = 4)))")

#= ── Sample dispatchers ─────────────────────────────────────────────────── =#

"""
    accumulate_samples(f, n; parallel=false) -> OnlineAccumulator

Call `f()` exactly `n` times and accumulate scalar return values online.
When `parallel=true`, per-thread accumulators are merged via Chan's algorithm.

```julia
acc = accumulate_samples(1000; parallel=true) do
    my_expensive_computation()
end
```
"""
function accumulate_samples(f::Function, n::Int; parallel::Bool = false)
    if parallel
        nt = Threads.nthreads()
        accs = [OnlineAccumulator() for _ in 1:nt]
        Threads.@threads for _ in 1:n
            update!(accs[Threads.threadid()], f())
        end
        return reduce(merge, accs)
    else
        acc = OnlineAccumulator()
        for _ in 1:n
            update!(acc, f())
        end
        return acc
    end
end

"""Like [`accumulate_samples`](@ref) but merges into an existing accumulator."""
function accumulate_samples!(f::Function, acc::OnlineAccumulator, n::Int; parallel::Bool = false)
    return merge!(acc, accumulate_samples(f, n; parallel))
end

"""
    accumulate_vector_samples(body!, n, k; parallel=false) -> Vector{OnlineAccumulator}

Execute `body!(accs)` exactly `n` times, where `accs` is a `k`-element vector
of [`OnlineAccumulator`](@ref)s. The caller should call `update!(accs[j], val)`
inside `body!` to record observations. When `parallel=true` each thread gets
its own accumulator vector; results are merged afterwards.

This avoids per-sample allocation — only the accumulators are mutated.

```julia
accs = accumulate_vector_samples(1000, 2; parallel=true) do accs
    x = rand()
    update!(accs[1], x)
    update!(accs[2], x^2)
end
```
"""
function accumulate_vector_samples(body!::Function, n::Int, k::Int; parallel::Bool = false)
    if parallel
        nt = Threads.nthreads()
        all_accs = [[OnlineAccumulator() for _ in 1:k] for _ in 1:nt]
        Threads.@threads for _ in 1:n
            body!(all_accs[Threads.threadid()])
        end
        return [reduce(merge, [all_accs[t][j] for t in 1:nt]) for j in 1:k]
    else
        accs = [OnlineAccumulator() for _ in 1:k]
        for _ in 1:n
            body!(accs)
        end
        return accs
    end
end

"""Like [`accumulate_vector_samples`](@ref) but merges into existing accumulators."""
function accumulate_vector_samples!(body!::Function, accs::Vector{OnlineAccumulator}, n::Int; parallel::Bool = false)
    new_accs = accumulate_vector_samples(body!, n, length(accs); parallel)
    for j in eachindex(accs)
        merge!(accs[j], new_accs[j])
    end
    return accs
end

#= ── MLMC core functions ────────────────────────────────────────────────── =#

"""
    default_variance_qoi(qoi_functions)

Return a callable `out -> Σᵢ qᵢ(out)²` used as the default scalar QoI
for variance-based sample allocation when multiple QoIs are present.
"""
default_variance_qoi(qoi_functions) = out -> sum(q(out)^2 for q in qoi_functions)

"""
    variance_per_level(levels, qoi_functions, samples_per_level, draw_parameters;
                       variance_qoi=nothing, parallel=false)
                       -> (variances_corrections, variances)

Estimate the variance of a scalar QoI and its multilevel corrections at each
level. Statistics are computed online (Welford's algorithm).

The returned variances drive optimal sample allocation via
[`optimal_samples_per_level`](@ref). A single scalar `variance_qoi` is used for
allocation; the individual `qoi_functions` are only needed to construct the
default `variance_qoi`.

# Arguments
- `levels`: Vector of model evaluators `[L₁, …, Lₗ]`, one per fidelity level.
  Each `Lₗ(params) -> model_output` runs the forward model.
- `qoi_functions`: Vector of QoI extractors `[q₁, …, qQ]`.
  Each `qⱼ(model_output) -> scalar`. Used to construct the default `variance_qoi`.
- `samples_per_level`: Pilot sample counts, one per level.
- `draw_parameters`: `() -> params`.

# Keyword Arguments
- `variance_qoi`: `v(model_output) -> scalar` whose correction variance drives
  allocation. Default: `v(out) = Σᵢ qᵢ(out)²`.
- `parallel::Bool = false`: Use threading within each level.

# Returns
`(variances_corrections, variances)`:
- `variances_corrections[l]` = `Var[v(Lₗ₊₁(p)) − v(Lₗ(p))]` for `l = 1…L−1`
- `variances[l]` = `Var[v(Lₗ(p))]` for `l = 1…L`

For a single-level ensemble `variances_corrections` is an empty vector.
"""
function variance_per_level(
    levels::AbstractVector{<:Function},
    qoi_functions::AbstractVector{<:Function},
    samples_per_level::AbstractVector{<:Integer},
    draw_parameters::Function;
    variance_qoi::Union{Function, Nothing} = nothing,
    parallel::Bool = false,
)
    n_levels = length(levels)
    @assert length(samples_per_level) == n_levels "samples_per_level length must match levels"

    vqoi = something(variance_qoi, default_variance_qoi(qoi_functions))

    variances = zeros(Float64, n_levels)
    variances_corrections = zeros(Float64, max(n_levels - 1, 0))

    # Level 1: plain Monte Carlo
    acc1 = accumulate_samples(samples_per_level[1]; parallel) do
        vqoi(levels[1](draw_parameters()))
    end
    variances[1] = get_variance(acc1)

    # Levels 2…L: correction + fine value for the variance QoI
    for lvl in 2:n_levels
        accs = accumulate_vector_samples(samples_per_level[lvl], 2; parallel) do accs
            params = draw_parameters()
            vf = vqoi(levels[lvl](params))
            vc = vqoi(levels[lvl - 1](params))
            update!(accs[1], vf - vc)
            update!(accs[2], vf)
        end
        variances_corrections[lvl - 1] = get_variance(accs[1])
        variances[lvl] = get_variance(accs[2])
    end

    return variances_corrections, variances
end

"""
    optimal_samples_per_level(variances_corrections, variances, cost_per_level, tolerance)

Compute optimal sample counts using the classical MLMC allocation formula that
minimises total work for a target mean-square-error budget.

# Arguments
- `variances_corrections`: `Var[correction]` at levels 2…L (length `L−1`).
- `variances`: `Var[QoI]` at each level (length `L`). Only `variances[1]` is
  used directly; levels 2+ draw from `variances_corrections`.
- `cost_per_level`: Cost per sample at each level (length `L`).
- `tolerance`: Target RMSE. Variance budget = `tolerance² / 2`.

# Returns
Vector of optimal sample counts (integers).
"""
function optimal_samples_per_level(
    variances_corrections::AbstractVector{<:Real},
    variances::AbstractVector{<:Real},
    cost_per_level::AbstractVector{<:Real},
    tolerance::Real,
)
    n_levels = length(variances)
    @assert length(cost_per_level) == n_levels
    @assert length(variances_corrections) == max(n_levels - 1, 0)
    @assert tolerance > 0 "Tolerance must be positive"

    V = zeros(Float64, n_levels)
    V[1] = variances[1]
    for l in 2:n_levels
        V[l] = variances_corrections[l - 1]
    end

    sum_sqrt = sum(sqrt(V[l] * cost_per_level[l]) for l in 1:n_levels)

    optimal_samples = zeros(Int, n_levels)
    for l in 1:n_levels
        raw = (2 / tolerance^2) * sqrt(V[l] / cost_per_level[l]) * sum_sqrt
        optimal_samples[l] = if raw > typemax(Int)
            typemax(Int)
        else
            ceil(Int, raw)
        end
    end

    return optimal_samples
end

"""
    mlmc_estimate(levels, qoi_functions, samples_per_level, draw_parameters;
                  parallel=false) -> Vector{Float64}

Compute MLMC estimates of `E[qⱼ]` for each quantity of interest, using
pre-specified sample counts per level. Statistics are accumulated online.

The estimator for each QoI `qⱼ` is the telescoping sum:

```math
\\hat{Q}_j = \\frac{1}{N_1}\\sum_{i=1}^{N_1} q_j\\bigl(L_1(p^{(i)})\\bigr)
    + \\sum_{l=2}^{L} \\frac{1}{N_l}\\sum_{i=1}^{N_l}
        \\Bigl[q_j\\bigl(L_l(p^{(i)})\\bigr) - q_j\\bigl(L_{l-1}(p^{(i)})\\bigr)\\Bigr]
```

For a single level this reduces to standard Monte Carlo.

# Arguments
- `levels`: `[L₁, …, Lₗ]` — model evaluators, one per fidelity level.
  Each `Lₗ(params) -> model_output`.
- `qoi_functions`: `[q₁, …, qQ]` — QoI extractors.
  Each `qⱼ(model_output) -> scalar`.
- `samples_per_level`: `[N₁, …, Nₗ]` — sample counts at each level.
- `draw_parameters`: `() -> params`.

# Keyword Arguments
- `parallel::Bool = false`: Use threading within each level.

# Returns
`Vector{Float64}` of length `Q` with estimates `[E[q₁], …, E[qQ]]`.
"""
function mlmc_estimate(
    levels::AbstractVector{<:Function},
    qoi_functions::AbstractVector{<:Function},
    samples_per_level::AbstractVector{<:Integer},
    draw_parameters::Function;
    parallel::Bool = false,
)
    n_levels = length(levels)
    n_qois = length(qoi_functions)
    @assert length(samples_per_level) == n_levels "samples_per_level length must match levels"
    @assert all(n -> n >= 1, samples_per_level) "All sample counts must be ≥ 1"

    estimates = zeros(Float64, n_qois)

    # Level 1: plain expectations
    accs = accumulate_vector_samples(samples_per_level[1], n_qois; parallel) do accs
        out = levels[1](draw_parameters())
        for j in 1:n_qois
            update!(accs[j], qoi_functions[j](out))
        end
    end
    for j in 1:n_qois
        estimates[j] = get_mean(accs[j])
    end

    # Levels 2…L: correction estimators
    for lvl in 2:n_levels
        accs = accumulate_vector_samples(samples_per_level[lvl], n_qois; parallel) do accs
            params = draw_parameters()
            out_f = levels[lvl](params)
            out_c = levels[lvl - 1](params)
            for j in 1:n_qois
                update!(accs[j], qoi_functions[j](out_f) - qoi_functions[j](out_c))
            end
        end
        for j in 1:n_qois
            estimates[j] += get_mean(accs[j])
        end
    end

    return estimates
end

"""
    mlmc_estimate_adaptive(levels, qoi_functions, draw_parameters;
                          tolerance=missing, relative_tolerance=1e-3,
                          cost_per_level=missing, variance_qoi=nothing,
                          initial_samples=100, parallel=false,
                          max_iterations=20, info_level=1, warm_start=nothing)
                          -> MLMCResult

Adaptively compute MLMC estimates by running pilot samples, computing the
optimal allocation, and iteratively adding samples until the budget is met.

The cost model is handled as follows:
- `cost_per_level` may be either a single `missing` value or a vector of
  real-valued costs.
- If `cost_per_level === missing`, the level costs are estimated online from the
  actual wall-clock time of each level evaluation, or from an explicit
  `(output, cost)` tuple returned by the level function when available.
- If a fixed cost vector is supplied, those values are used directly.

All QoI means and the allocation variance are maintained as online accumulators,
so new batches are merged without reprocessing earlier data.

# Algorithm
1. Run `initial_samples` at every level to obtain pilot variance estimates.
2. Use [`optimal_samples_per_level`](@ref) to compute target sample counts.
3. Draw additional samples at any level where the current count is below target.
4. Re-estimate variances from all accumulated samples and repeat from step 2.
5. Converge when no level needs more samples.

# Arguments
- `levels`: Model evaluators `[L₁, …, Lₗ]`, one per fidelity level.
- `qoi_functions`: QoI extractors `[q₁, …, qQ]`, each `q(model_output) -> scalar`.
- `draw_parameters`: `() -> params`.

# Keyword Arguments
- `cost_per_level`: Either `missing` or a length-`L` vector of positive costs.
  If this is `missing`, all level costs are estimated adaptively during the run.
  If a level returns `(output, cost)`, that explicit cost is used; otherwise the
  elapsed wall-clock time for the evaluation is used.
- `tolerance`: Absolute target RMSE. If provided, this is used directly.
- `relative_tolerance`: Relative target RMSE, used only when `tolerance` is
    `missing`. The effective tolerance is computed after warmup as
    `relative_tolerance * qoi_after_warmup`, where `qoi_after_warmup` is
    `abs(Q)` for a single QoI and `norm(Q)` for multiple QoIs.
- `variance_qoi`: Scalar `v(model_output) -> scalar` for allocation.
  Default: `v(out) = Σᵢ qᵢ(out)²`.
- `initial_samples::Int = 100`: Pilot samples per level (≥ 2).
- `parallel::Bool = false`: Thread samples within each level.
- `max_iterations::Int = 20`: Safety limit on refinement iterations.
- `info_level::Int = 1`: Print MLMC progress summaries when `> 0`, including
    warmup and per-iteration statistics. The cost per level shown is the one the
    allocation uses: that of a new sample of the level, `draw_cost` included.
- `warm_start = nothing`: An [`MLMCResult`](@ref) to start from, and only levels
    with fewer than `min_samples` samples get warm-up samples, so
    `initial_samples` is not used. Its `cost` becomes the `warm_start_cost` of
    the result.
    - On the same levels (same `level_names`) the run continues it: the same
      samples, accumulators and level costs (when `cost_per_level` is `missing`).
    - On other levels its stored samples are reused (it must keep them, see
      `keep_samples`): levels are matched by name, and every stored sample that
      has the evaluations of a level of this hierarchy (and of the level below)
      becomes a sample of that level (see [`assign_samples`](@ref), with
      `split`). With `complete = true`, samples that have only the upper level
      of a pair, e.g. the samples of a Monte Carlo run on the finest level, get
      the lower level evaluated on their parameters and become samples of that
      pair; this is new cost, usually small next to the reused evaluations.
    This covers a probe ([`mlmc_result`](@ref)), a Monte Carlo result, and an
    MLMC result on another hierarchy.
- `level_names = nothing`: Names of the levels; default those of `warm_start`,
    or `"level 1"`, `"level 2"`, …. Needed to reuse the samples of a result on
    other levels.
- `keep_samples = true`: Keep the samples and the evaluations of every level on
    them in the result (`result.store`), so that MC, MLMC and the probe can reuse
    them. With `false` the result holds only the accumulators (constant memory)
    and can only be continued on the same levels. `keep_params = true` keeps the
    parameters of the samples, which are needed to evaluate other levels on
    them; `keep_outputs = false` the level outputs.
- `split = :equal`, `complete = true`: see `warm_start`.
- `weights = nothing`: Level weights for scaled corrections `w_l Q_l - w_{l-1} Q_{l-1}`
    (`weights[l][j]`, the variance QoI last; see [`MLMCResult`](@ref) and
    [`regression_weights`](@ref)). Default: those of `warm_start` if it is on the
    same levels, otherwise all 1 (plain MLMC). The weights of a run cannot change
    when it is continued on the same levels, since its accumulators hold the
    weighted corrections.
- `variance_fraction::Real = 0.5`: The share of `tolerance²` given to the
    statistical error (the variance of the estimator); the rest is left for the
    bias of the finest level against the true value, as in standard MLMC. Use
    `1` when the finest level is the reference itself, or when the bias is
    already taken out of `tolerance`: the RMSE then reaches `tolerance` with half
    the samples of the default.
- `draw_cost::Real = 0`: Cost of drawing a sample, shared by all the levels
    evaluated on it and not part of their own costs (e.g. a random field that
    every level upscales). It is paid once per new sample: in the allocation it
    is added to the cost of every level (to the first level with `nested`, which
    every sample includes), and `draw_cost` times the number of new samples is
    added to the cost of the run.
- `min_samples::Int = 2`: With `warm_start`, the number of samples every level
    has before the first allocation; levels with fewer are topped up in the
    warm-up. Raise it when the warm start has few samples per level, since the
    allocation trusts the variances it gives.
- `nested::Bool = false`: Let the levels share samples (see [`MLMCResult`](@ref)):
    a new sample for level `l` is evaluated on all the levels `1:l` and enters
    every one of them, and the stored samples of a `warm_start` enter every level
    they have the evaluations for, instead of being split among the levels. The
    allocation is that of multifidelity Monte Carlo: `N_l ∝ √(D_l / c_l)`, with
    `c_l` the cost of level `l` alone (also the meaning of a fixed
    `cost_per_level`) and `D_l = V_l + 2 Σ_{m>l} Cov(Δ_l, Δ_m)` the variance of
    the contribution `Δ_l` of level `l` plus its covariances with the levels
    above, made non-increasing towards the top. Best with scaled corrections
    (`weights`), which make the covariances small. Needs `keep_samples = true`.
    With `complete = true`, warm-start samples that miss a level below their
    highest one get the missing levels evaluated.

# Returns
An [`MLMCResult`](@ref) with the estimates (`result.estimates`, length `Q`), their
RMSE, the samples per level (`result.samples`) and the cost: in total, of the
warm start and of the samples this run added ([`new_cost`](@ref)). It can be
passed as `warm_start` to a new run.
"""
function mlmc_estimate_adaptive(
    levels::AbstractVector{<:Function},
    qoi_functions::AbstractVector{<:Function},
    draw_parameters::Function;
    relative_tolerance::Union{Real, Missing} = 1e-2,
    tolerance::Union{Real, Missing} = missing,
    cost_per_level::Union{AbstractVector{<:Real}, Missing} = missing,
    variance_qoi::Union{Function, Nothing} = nothing,
    initial_samples::Int = 100,
    parallel::Bool = false,
    max_iterations::Int = 20,
    iteration_cost_limit::Union{Real, Missing} = 1,
    info_level::Int = 1,
    warm_start::Union{Nothing, MLMCResult} = nothing,
    min_samples::Int = 2,
    level_names = nothing,
    keep_samples::Bool = true,
    keep_params::Bool = true,
    keep_outputs::Bool = false,
    split::Symbol = :equal,
    complete::Bool = true,
    weights = nothing,
    nested::Bool = false,
    draw_cost::Real = 0.0,
    variance_fraction::Real = 0.5,
)
    n_levels = length(levels)
    n_qois = length(qoi_functions)
    @assert cost_per_level === missing || length(cost_per_level) == n_levels
    @assert !ismissing(tolerance) || !ismissing(relative_tolerance) "Either tolerance or relative_tolerance must be provided"
    if !ismissing(tolerance)
        @assert tolerance > 0 "Tolerance must be positive"
    end
    if !ismissing(relative_tolerance)
        @assert relative_tolerance > 0 "relative_tolerance must be positive"
    end
    @assert initial_samples >= 2 "Need at least 2 initial samples to estimate variance"
    @assert info_level >= 0 "info_level must be non-negative"
    @assert min_samples >= 2 "Need at least 2 samples per level to estimate variance"
    nested && !keep_samples && throw(ArgumentError("nested samples need keep_samples = true"))
    draw_cost >= 0 || throw(ArgumentError("draw_cost must be non-negative"))
    0 < variance_fraction <= 1 || throw(ArgumentError("variance_fraction must be in (0, 1]"))
    # The allocations below give a variance of ε²/2 for a tolerance ε: scale ε
    # so that the variance is variance_fraction · tolerance²
    budget_scale = sqrt(2 * variance_fraction)
    n_drawn = Threads.Atomic{Int}(0)
    # Draw the parameters of a new sample, counting the draws for `draw_cost`
    draw_counted() = (Threads.atomic_add!(n_drawn, 1); draw_parameters())

    if ismissing(cost_per_level)
        cost_per_level = ones(Float64, n_levels)
        estimate_cost = true
    else
        estimate_cost = false
    end

    vqoi = something(variance_qoi, default_variance_qoi(qoi_functions))
    # Costs for the allocation: the cost of a new sample of each level, the
    # shared draw included (once per sample: on the first level when nested)
    function allocation_costs()
        c = Float64.(cost_per_level)
        nested ? (c[1] += draw_cost) : (c .+= draw_cost)
        return c
    end

    function eval_level(level, params)
        t0 = time_ns()
        out = level(params)
        elapsed = (time_ns() - t0) / 1e9
        if out isa Tuple && length(out) == 2
            out_value, explicit_cost = out
            if explicit_cost isa Real && isfinite(Float64(explicit_cost))
                return out_value, Float64(explicit_cost)
            end
        end
        return out, elapsed
    end

    # Per-level accumulators:
    #   indices 1:n_qois   → QoI values (level 1) or QoI corrections (levels 2+)
    #   index   n_qois+1   → variance_qoi value (level 1) or correction (levels 2+)
    k = n_qois + 1
    accs = [[OnlineAccumulator() for _ in 1:k] for _ in 1:n_levels]
    cost_accs = [OnlineAccumulator() for _ in 1:n_levels]
    warmup_counts = fill(initial_samples, n_levels)
    warm_start_cost = 0.0
    names = isnothing(level_names) ? (isnothing(warm_start) ? ["level $l" for l in 1:n_levels] : warm_start.names) :
            collect(String, string.(level_names))
    @assert length(names) == n_levels "got $(length(names)) level names for $n_levels levels"
    @assert allunique(names) "level names must be unique"
    store = keep_samples ? SampleStore(; keep_params, keep_outputs) : nothing
    level_samples = [Int[] for _ in 1:n_levels]
    completable = Tuple{Int, Int}[]
    same_levels = !isnothing(warm_start) && names == warm_start.names
    # Continue the accumulators of the warm start, or rebuild them from its samples
    continued = same_levels && !nested && !warm_start.nested
    w = if !isnothing(weights)
        continued && !(collect.(weights) ≈ warm_start.weights) && throw(ArgumentError(
            "weights differ from those of warm_start on the same levels; its accumulators hold its weighted corrections"))
        [collect(Float64, x) for x in weights]
    elseif same_levels
        warm_start.weights
    else
        [ones(k) for _ in 1:n_levels]
    end
    @assert length(w) == n_levels && all(x -> length(x) == k, w) "weights must have one vector of length $k (QoIs and variance QoI) per level"
    @assert all(w[end] .== 1) "the weights of the top level must be 1"
    if !isnothing(warm_start)
        warm_start_cost = warm_start.cost
        if same_levels && !nested && warm_start.nested && !isnothing(warm_start.store)
            continued = false
        elseif same_levels && !nested && warm_start.nested
            throw(ArgumentError("warm_start has nested samples but kept no store to split them among the levels"))
        end
        if continued
            @assert all(a -> length(a) == k, warm_start.accs) "warm_start has a different number of QoIs"
            accs = deepcopy(warm_start.accs)
            cost_accs = deepcopy(warm_start.cost_accs)
            store = deepcopy(warm_start.store)
            level_samples = isnothing(store) ? level_samples : deepcopy(warm_start.level_samples)
            if !keep_samples
                store = nothing
                level_samples = [Int[] for _ in 1:n_levels]
            end
        else
            isnothing(warm_start.store) && throw(ArgumentError(
                "warm_start has the levels $(warm_start.names), not $names, and kept no samples to reuse (keep_samples = false)"))
            store = deepcopy(warm_start.store)
            store.keep_outputs = keep_outputs
            level_samples, completable = nested ? nested_samples(store, names) :
                                         assign_samples(store, names; split, variance_qoi, weights = w)
            complete || empty!(completable)
            accs, cost_accs = level_accumulators(store, names, level_samples, n_qois; variance_qoi, weights = w, nested)
            n_qois_stored = something(findfirst(n -> !isempty(evaluated_samples(store, n)), names), 0)
            n_qois_stored > 0 && @assert length(store.records[names[n_qois_stored]].values[1]) == n_qois "warm_start has a different number of QoIs"
        end
        if estimate_cost
            for lvl in 1:n_levels
                get_count(cost_accs[lvl]) > 0 && (cost_per_level[lvl] = get_mean(cost_accs[lvl]))
            end
        end
        warmup_counts = [max(0, min_samples - get_count(accs[lvl][k])) for lvl in 1:n_levels]
        info_level > 0 && @info "MLMC warm start from $(join(warm_start.names, " → ")) for $(join(names, " → ")) with $([get_count(a[k]) for a in accs]) samples" *
            (isempty(completable) ? "" : ", completing $(length(completable)) samples")
    end
    # Cost already spent, to get the cost of the evaluations of this run
    counts_before = [get_count(accs[lvl][k]) for lvl in 1:n_levels]
    cost_sums_before = [get_count(a) * get_mean(a) for a in cost_accs]
    store_cost_before = isnothing(store) ? 0.0 : store_cost(store)
    store_lock = ReentrantLock()

    # Evaluate a level, record it on sample s of the store, and return its QoIs and variance QoI
    function evaluate_and_record(lvl, params, s)
        out, cost = eval_level(levels[lvl], params)
        q = Float64[qoi_functions[j](out) for j in 1:n_qois]
        v = Float64(vqoi(out))
        if !isnothing(store)
            lock(store_lock) do
                record!(store, names[lvl], s, q, v, cost, out)
            end
        end
        return q, v, cost
    end
    function new_sample(params)
        isnothing(store) && return 0
        return lock(() -> add_sample!(store, params), store_lock)
    end
    function assign_sample!(lvl, s)
        isnothing(store) && return
        lock(() -> push!(level_samples[lvl], s), store_lock)
    end

    # Sample body for a given level
    function sample_body(lvl)
        if lvl == 1
            return function (thread_accs)
                params = draw_counted()
                s = new_sample(params)
                q, v, cost = evaluate_and_record(1, params, s)
                for j in 1:n_qois
                    update!(thread_accs[j], w[1][j] * q[j])
                end
                update!(thread_accs[k], w[1][k] * v)
                assign_sample!(1, s)
                if estimate_cost
                    update!(cost_accs[lvl], cost)
                    cost_per_level[lvl] = get_mean(cost_accs[lvl])
                end
            end
        else
            return function (thread_accs)
                params = draw_counted()
                s = new_sample(params)
                qf, vf, cost_f = evaluate_and_record(lvl, params, s)
                qc, vc, cost_c = evaluate_and_record(lvl - 1, params, s)
                for j in 1:n_qois
                    update!(thread_accs[j], w[lvl][j] * qf[j] - w[lvl - 1][j] * qc[j])
                end
                update!(thread_accs[k], w[lvl][k] * vf - w[lvl - 1][k] * vc)
                assign_sample!(lvl, s)
                if estimate_cost
                    update!(cost_accs[lvl], cost_f + cost_c)
                    cost_per_level[lvl] = get_mean(cost_accs[lvl])
                end
            end
        end
    end

    # Nested samples: the accumulators are rebuilt from the store after new
    # evaluations, since a sample enters several levels
    function rebuild!()
        level_samples, _ = nested_samples(store, names)
        accs, cost_accs = level_accumulators(store, names, level_samples, n_qois; variance_qoi, weights = w, nested = true)
        if estimate_cost
            for lvl in 1:n_levels
                get_count(cost_accs[lvl]) > 0 && (cost_per_level[lvl] = get_mean(cost_accs[lvl]))
            end
        end
    end
    if nested
        # Complete stored samples that miss levels below their highest one
        for (s, h) in completable
            params = sample_params(store, s)
            for lvl in 1:(h - 1)
                has_evaluation(store, names[lvl], s) || evaluate_and_record(lvl, params, s)
            end
        end
        rebuild!()
        # Draw `new[l]` samples evaluated on the levels 1:l
        function draw_nested!(new)
            for lvl in n_levels:-1:1
                new[lvl] > 0 || continue
                info_level > 1 && @info "\tLevels 1:$lvl: drawing $(new[lvl]) samples"
                body = function ()
                    params = draw_counted()
                    s = new_sample(params)
                    for l in lvl:-1:1
                        evaluate_and_record(l, params, s)
                    end
                end
                if parallel
                    Threads.@threads for _ in 1:new[lvl]
                        body()
                    end
                else
                    foreach(_ -> body(), 1:new[lvl])
                end
            end
            rebuild!()
        end
        # New samples per top level for the sample counts `target` (non-increasing
        # towards the top): a sample for level l also counts for the levels below
        function new_for(target, counts)
            new = zeros(Int, n_levels)
            for lvl in n_levels:-1:1
                new[lvl] = max(0, target[lvl] - counts[lvl] - sum(new[(lvl + 1):end]; init = 0))
            end
            return new
        end
        level_counts() = [length(level_samples[l]) for l in 1:n_levels]
        current_rmse() = [sqrt(max(nested_variance(nested_coefficients(store, names, level_samples, j, n_qois; weights = w),
            level_counts()), 0.0)) for j in 1:n_qois]

        first_target = isnothing(warm_start) ? fill(initial_samples, n_levels) : fill(min_samples, n_levels)
        warmup_new = new_for(first_target, level_counts())
        info_level > 0 && mlmc_print_iteration_start("Warmup", warmup_new, warmup_new)
        draw_nested!(warmup_new)
        estimate_now = [sum(get_mean(accs[l][j]) for l in 1:n_levels) for j in 1:n_qois]
        qoi_scale = max(n_qois == 1 ? abs(estimate_now[1]) : sqrt(sum(abs2, estimate_now)), eps(Float64))
        effective_tolerance = ismissing(tolerance) ? Float64(relative_tolerance) * qoi_scale : Float64(tolerance)
        info_level > 0 && mlmc_print_iteration_summary("Warmup", level_counts(), allocation_costs(), accs, n_qois,
            zeros(Int, n_levels), zeros(Int, n_levels); rmse = current_rmse())

        converged = false
        completed_iterations = 0
        for iter in 1:max_iterations
            completed_iterations = iter
            if estimate_cost
                for lvl in 1:n_levels
                    (!isfinite(cost_per_level[lvl]) || cost_per_level[lvl] <= 0) && (cost_per_level[lvl] = 1.0)
                end
            end
            c = allocation_costs()
            D = nested_coefficients(store, names, level_samples, k, n_qois; variance_qoi, weights = w)
            a = nested_allocation(D, c)
            # N = t a with variance Σ D_l / N_l = variance_fraction · tolerance²
            t = 2 * sum(a[l] > 0 ? max(D[l], 0.0) / a[l] : 0.0 for l in 1:n_levels) / (budget_scale * effective_tolerance)^2
            target = [min(t * a[l], Float64(typemax(Int) ÷ 2)) for l in 1:n_levels]
            target = ceil.(Int, target)
            counts = level_counts()
            requested = target .- counts
            new = new_for(target, counts)
            # Cap the cost of the new samples per top level, as in the independent case
            for lvl in 1:n_levels
                max_new = c[end] * iteration_cost_limit / max(sum(c[1:lvl]), eps(Float64))
                isfinite(max_new) && (new[lvl] = min(new[lvl], max(1, floor(Int, max_new))))
            end
            info_level > 0 && mlmc_print_iteration_start(iter, requested, new)
            if all(n -> n <= 0, new)
                converged = true
                break
            end
            draw_nested!(new)
            info_level > 0 && mlmc_print_iteration_summary("Iteration $iter", level_counts(), allocation_costs(), accs,
                n_qois, requested, new; rmse = current_rmse())
        end
        info_level > 0 && mlmc_print_iteration_summary("Final", level_counts(), allocation_costs(), accs, n_qois,
            zeros(Int, n_levels), zeros(Int, n_levels); rmse = current_rmse())
        if estimate_cost
            added = store_cost(store) - store_cost_before
        else
            counts = level_counts()
            added = sum((counts[l] - counts_before[l]) * cost_per_level[l] for l in 1:n_levels)
            cost_accs = [OnlineAccumulator(counts[l], Float64(cost_per_level[l]), 0.0) for l in 1:n_levels]
        end
        added += draw_cost * n_drawn[]
        result = MLMCResult(names, accs, cost_accs; cost = warm_start_cost + added, warm_start_cost,
            tolerance = effective_tolerance, converged, iterations = completed_iterations, store, level_samples,
            weights = w, nested = true)
        if info_level > 0
            println("Completed iterations: $(completed_iterations), converged: $(converged)")
            show(stdout, MIME"text/plain"(), result)
            flush_output()
        end
        return result
    end

    # Complete stored samples that have only the upper level of a pair
    for (s, lvl) in completable
        params = sample_params(store, s)
        qc, vc, cost_c = evaluate_and_record(lvl - 1, params, s)
        qf = sample_values(store, names[lvl], s)
        vf = sample_vq(store, names[lvl], s, variance_qoi)
        for j in 1:n_qois
            update!(accs[lvl][j], w[lvl][j] * qf[j] - w[lvl - 1][j] * qc[j])
        end
        update!(accs[lvl][k], w[lvl][k] * vf - w[lvl - 1][k] * vc)
        push!(level_samples[lvl], s)
        update!(cost_accs[lvl], sample_cost(store, names[lvl], s) + cost_c)
        estimate_cost && (cost_per_level[lvl] = get_mean(cost_accs[lvl]))
    end
    if !isempty(completable)
        warmup_counts = [max(0, min_samples - get_count(accs[lvl][k])) for lvl in 1:n_levels]
    end

    # Warmup samples
    if info_level > 0
        mlmc_print_iteration_start("Warmup", warmup_counts, warmup_counts)
    end
    for lvl in 1:n_levels
        warmup_counts[lvl] > 0 || continue
        info_level > 1 && @info "\tLevel $lvl: drawing $(warmup_counts[lvl]) samples"
        accumulate_vector_samples!(sample_body(lvl), accs[lvl], warmup_counts[lvl]; parallel)
        if estimate_cost
            cost_per_level[lvl] = get_mean(cost_accs[lvl])
        end
    end
    current_counts = [get_count(accs[lvl][k]) for lvl in 1:n_levels]

    warmup_estimate = [sum(get_mean(accs[lvl][j]) for lvl in 1:n_levels) for j in 1:n_qois]
    qoi_after_warmup = n_qois == 1 ? abs(warmup_estimate[1]) : sqrt(sum(abs2, warmup_estimate))
    qoi_scale = max(qoi_after_warmup, eps(Float64))
    effective_tolerance = ismissing(tolerance) ? Float64(relative_tolerance) * qoi_scale : Float64(tolerance)

    if info_level > 0
        mlmc_print_iteration_summary(
            "Warmup",
            current_counts,
            allocation_costs(),
            accs,
            n_qois,
            zeros(Int, n_levels),
            zeros(Int, n_levels),
        )
    end

    # Iterative refinement
    converged = false
    completed_iterations = 0
    for iter in 1:max_iterations
        completed_iterations = iter
        variances = zeros(Float64, n_levels)
        variances_corrections = zeros(Float64, max(n_levels - 1, 0))
        variances[1] = get_variance(accs[1][k])
        for l in 2:n_levels
            variances_corrections[l - 1] = get_variance(accs[l][k])
        end

        for lvl in 1:n_levels
            if estimate_cost
                if !isfinite(cost_per_level[lvl]) || cost_per_level[lvl] <= 0
                    cost_per_level[lvl] = 1.0
                end
            end
        end

        c = allocation_costs()
        target = optimal_samples_per_level(variances_corrections, variances, c, budget_scale * effective_tolerance)
        requested = target .- current_counts
        needed = copy(requested)

        # Cap the new work per level at iteration_cost_limit samples of the top level
        max_cost = c[end] * iteration_cost_limit
        for lvl in 1:n_levels
            level_cost = max(c[lvl], eps(Float64))
            max_new = max_cost / level_cost
            needed[lvl] = isfinite(max_new) ? clamp(needed[lvl], 0, max(1, floor(Int, max_new))) : max(needed[lvl], 0)
        end

        if info_level > 0
            mlmc_print_iteration_start(iter, requested, needed)
        end

        if all(n -> n <= 0, needed)
            converged = true
            break
        end

        for lvl in 1:n_levels
            if needed[lvl] > 0
                info_level > 1 && @info "\tLevel $lvl: drawing $(needed[lvl]) samples"
                accumulate_vector_samples!(sample_body(lvl), accs[lvl], needed[lvl]; parallel)
                current_counts[lvl] += needed[lvl]
            end
        end

        if info_level > 0
            mlmc_print_iteration_summary("Iteration $iter", current_counts, allocation_costs(), accs, n_qois, requested, needed)
        end
    end

    if info_level > 0
        mlmc_print_iteration_summary(
            "Final",
            current_counts,
            allocation_costs(),
            accs,
            n_qois,
            zeros(Int, n_levels),
            zeros(Int, n_levels),
        )
    end

    # Cost of this run: the measured costs of all its evaluations (from the store,
    # which also has the completions), or the fixed costs per sample
    if estimate_cost
        added = !isnothing(store) ? store_cost(store) - store_cost_before :
                sum(get_count(cost_accs[l]) * get_mean(cost_accs[l]) - cost_sums_before[l] for l in 1:n_levels)
    else
        added = sum((current_counts[l] - counts_before[l]) * cost_per_level[l] for l in 1:n_levels)
        cost_accs = [OnlineAccumulator(current_counts[l], Float64(cost_per_level[l]), 0.0) for l in 1:n_levels]
    end
    added += draw_cost * n_drawn[]
    result = MLMCResult(names, accs, cost_accs; cost = warm_start_cost + added, warm_start_cost,
        tolerance = effective_tolerance, converged, iterations = completed_iterations, store, level_samples, weights = w)
    if info_level > 0
        println("Completed iterations: $(completed_iterations), converged: $(converged)")
        show(stdout, MIME"text/plain"(), result)
        flush_output()
    end
    return result
end

"""
    mc_estimate_adaptive(level, qoi_functions, draw_parameters; level_name = nothing,
                         warm_start = nothing, kwargs...) -> MLMCResult

Adaptive Monte Carlo on `level`: samples until the estimated RMSE of the
`variance_qoi` meets the tolerance. This is [`mlmc_estimate_adaptive`](@ref) with
a single level, and takes the same keyword arguments, except that
`iteration_cost_limit` defaults to `Inf`: each iteration adds all the samples
the current variance estimate asks for.

`warm_start` may be any [`MLMCResult`](@ref) that kept its samples: every
stored sample with an evaluation of the level `level_name` is reused, e.g. the
fine-level samples of an MLMC run (the top level of a hierarchy is evaluated on
every sample of its corrections) or of a level probe, or an earlier Monte Carlo
run. `level_name` defaults to the finest level of `warm_start`.
"""
function mc_estimate_adaptive(level::Function, qoi_functions::AbstractVector{<:Function}, draw_parameters::Function;
        level_name = nothing, warm_start::Union{Nothing, MLMCResult} = nothing, iteration_cost_limit = Inf, kwargs...)
    name = string(something(level_name, isnothing(warm_start) ? "level 1" : last(warm_start.names)))
    return mlmc_estimate_adaptive(Function[level], qoi_functions, draw_parameters;
        level_names = [name], warm_start, iteration_cost_limit, kwargs...)
end

"""
    evaluate_monte_carlo(n_samples, draw_parameters, level, qoi_functions;
                         parallel=false) -> Vector{Float64}

Standard (single-level) Monte Carlo estimator for multiple QoIs.

# Arguments
- `n_samples`: Number of samples.
- `draw_parameters`: `() -> params`.
- `level`: Model evaluator `L(params) -> model_output`.
- `qoi_functions`: `[q₁, …, qQ]` — QoI extractors.

# Returns
`Vector{Float64}` of length `Q` with estimates `[E[q₁], …, E[qQ]]`.
"""
function evaluate_monte_carlo(
    n_samples::Integer,
    draw_parameters::Function,
    level::Function,
    qoi_functions::AbstractVector{<:Function};
    parallel::Bool = false,
)
    n_qois = length(qoi_functions)
    accs = accumulate_vector_samples(n_samples, n_qois; parallel) do accs
        out = level(draw_parameters())
        for j in 1:n_qois
            update!(accs[j], qoi_functions[j](out))
        end
    end
    return [get_mean(accs[j]) for j in 1:n_qois]
end

"""
    evaluate_monte_carlo(n_samples, draw_parameters, qoi_function;
                         parallel=false) -> Float64

Standard Monte Carlo estimator of `E[Q]` for a single scalar QoI.
"""
function evaluate_monte_carlo(
    n_samples::Integer,
    draw_parameters::Function,
    qoi_function::Function;
    parallel::Bool = false,
)
    acc = accumulate_samples(n_samples; parallel) do
        qoi_function(draw_parameters())
    end
    return get_mean(acc)
end

"""
    mlmc_estimate_vector_qoi(levels, qoi_function, samples_per_level, draw_parameters;
                              parallel=false) -> Vector{Float64}

MLMC estimator for a single vector-valued QoI function.  The function must
return a vector of the **same length** for every evaluation.  Statistics are
accumulated online per component using the standard telescoping sum.

# Arguments
- `levels`: `[L₁, …, Lₗ]` — model evaluators, one per fidelity level.
- `qoi_function`: `q(model_output) -> AbstractVector` — a single QoI that
  returns a fixed-length vector.
- `samples_per_level`: `[N₁, …, Nₗ]` — sample counts at each level.
- `draw_parameters`: `() -> params`.

# Keyword Arguments
- `parallel::Bool = false`: Use threading within each level.

# Returns
`Vector{Float64}` of the same length as `qoi_function`'s output — the
component-wise MLMC mean estimate.
"""
function mlmc_estimate_vector_qoi(
    levels::AbstractVector{<:Function},
    qoi_function::Function,
    samples_per_level::AbstractVector{<:Integer},
    draw_parameters::Function;
    parallel::Bool = false,
)
    n_levels = length(levels)
    @assert length(samples_per_level) == n_levels

    # Determine output vector length from a probe evaluation
    k = length(qoi_function(levels[1](draw_parameters())))

    estimates = zeros(Float64, k)

    # Level 1: plain expectations
    accs = accumulate_vector_samples(samples_per_level[1], k; parallel) do accs
        qval = qoi_function(levels[1](draw_parameters()))
        for j in 1:k
            update!(accs[j], qval[j])
        end
    end
    for j in 1:k
        estimates[j] = get_mean(accs[j])
    end

    # Levels 2…L: corrections
    for lvl in 2:n_levels
        accs = accumulate_vector_samples(samples_per_level[lvl], k; parallel) do accs
            params = draw_parameters()
            qf = qoi_function(levels[lvl](params))
            qc = qoi_function(levels[lvl - 1](params))
            for j in 1:k
                update!(accs[j], qf[j] - qc[j])
            end
        end
        for j in 1:k
            estimates[j] += get_mean(accs[j])
        end
    end

    return estimates
end

"""
    evaluate_monte_carlo_vector_qoi(n_samples, draw_parameters, level, qoi_function;
                                     parallel=false) -> Vector{Float64}

Standard (single-level) Monte Carlo estimator for a single vector-valued QoI.

# Arguments
- `n_samples`: Number of samples.
- `draw_parameters`: `() -> params`.
- `level`: Model evaluator `L(params) -> model_output`.
- `qoi_function`: `q(model_output) -> AbstractVector` — must return a
  fixed-length vector.

# Returns
`Vector{Float64}` — the component-wise MC mean estimate.
"""
function evaluate_monte_carlo_vector_qoi(
    n_samples::Integer,
    draw_parameters::Function,
    level::Function,
    qoi_function::Function;
    parallel::Bool = false,
)
    # Determine output vector length from a probe evaluation
    k = length(qoi_function(level(draw_parameters())))

    accs = accumulate_vector_samples(n_samples, k; parallel) do accs
        qval = qoi_function(level(draw_parameters()))
        for j in 1:k
            update!(accs[j], qval[j])
        end
    end
    return [get_mean(accs[j]) for j in 1:k]
end

#= ── Sample collection ──────────────────────────────────────────────────── =#

"""
    MLMCSamples

Container holding raw QoI samples from an MLMC run.

# Fields
- `fine::Vector{Matrix{Float64}}`: `fine[lvl]` is `(n_qois × N_lvl)` — QoI
  values evaluated at the fine level.
- `coarse::Vector{Matrix{Float64}}`: `coarse[lvl]` is `(n_qois × N_lvl)` — QoI
  values evaluated at the coarse level (`lvl-1`). For level 1 this is a matrix
  of zeros (no coarser level exists).
- `corrections::Vector{Matrix{Float64}}`: `corrections[lvl] = fine[lvl] - coarse[lvl]`.
- `n_levels::Int`
- `n_qois::Int`
"""
struct MLMCSamples
    fine::Vector{Matrix{Float64}}
    coarse::Vector{Matrix{Float64}}
    corrections::Vector{Matrix{Float64}}
    n_levels::Int
    n_qois::Int
end

function MLMCSamples(samples::MLMCSamples, q::Function)
    fine = [reshape([q(samples.fine[lvl][:, s]...) for s in 1:size(samples.fine[lvl], 2)], 1, size(samples.fine[lvl], 2)) for lvl in 1:samples.n_levels]
    coarse = [reshape([q(samples.coarse[lvl][:, s]...) for s in 1:size(samples.coarse[lvl], 2)], 1, size(samples.coarse[lvl], 2)) for lvl in 1:samples.n_levels]
    corrections = fine .- coarse
    return MLMCSamples(fine, coarse, corrections, samples.n_levels, samples.n_qois)
end

"""
    mlmc_sample(levels, qoi_functions, samples_per_level, draw_parameters;
                parallel=false, netcdf_path=nothing) -> MLMCSamples

Run an MLMC sampling campaign and return (or save) all raw QoI samples.

For each level `l` and each sample `i`, the model is evaluated at the fine
level `l` and the coarse level `l−1` (with the *same* parameters), and every
QoI extractor is applied to both outputs.

# Arguments
- `levels`, `qoi_functions`, `samples_per_level`, `draw_parameters`: same as
  [`mlmc_estimate`](@ref).

# Keyword Arguments
- `parallel::Bool = false`: thread samples within each level.
- `netcdf_path::Union{String,Nothing} = nothing`: if a file path is given,
  all samples are written to a single NetCDF-4 file *in addition* to being
  returned.

# Returns
An [`MLMCSamples`](@ref) struct containing `fine`, `coarse`, and `corrections`
matrices for every level.
"""
function mlmc_sample(
    levels::AbstractVector{<:Function},
    qoi_functions::AbstractVector{<:Function},
    samples_per_level::AbstractVector{<:Integer},
    draw_parameters::Function;
    parallel::Bool = false,
    netcdf_path::Union{String, Nothing} = nothing,
)
    n_levels = length(levels)
    n_qois   = length(qoi_functions)
    @assert length(samples_per_level) == n_levels

    fine_arrays   = Vector{Matrix{Float64}}(undef, n_levels)
    coarse_arrays = Vector{Matrix{Float64}}(undef, n_levels)

    for lvl in 1:n_levels
        ns = samples_per_level[lvl]
        F = zeros(Float64, n_qois, ns)
        C = zeros(Float64, n_qois, ns)

        if parallel
            Threads.@threads for s in 1:ns
                params = draw_parameters()
                out_f = levels[lvl](params)
                for j in 1:n_qois
                    F[j, s] = qoi_functions[j](out_f)
                end
                if lvl > 1
                    out_c = levels[lvl - 1](params)
                    for j in 1:n_qois
                        C[j, s] = qoi_functions[j](out_c)
                    end
                end
            end
        else
            for s in 1:ns
                params = draw_parameters()
                out_f = levels[lvl](params)
                for j in 1:n_qois
                    F[j, s] = qoi_functions[j](out_f)
                end
                if lvl > 1
                    out_c = levels[lvl - 1](params)
                    for j in 1:n_qois
                        C[j, s] = qoi_functions[j](out_c)
                    end
                end
            end
        end

        fine_arrays[lvl]   = F
        coarse_arrays[lvl] = C
    end

    corr_arrays = [fine_arrays[l] .- coarse_arrays[l] for l in 1:n_levels]
    result = MLMCSamples(fine_arrays, coarse_arrays, corr_arrays, n_levels, n_qois)

    if netcdf_path !== nothing
        write_mlmc_samples_netcdf(result, netcdf_path)
    end

    return result
end

"""
    mlmc_estimate_from_samples(samples::MLMCSamples) -> Vector{Float64}

Compute the MLMC telescoping-sum estimate from pre-collected samples.
"""
function mlmc_estimate_from_samples(samples::MLMCSamples)
    estimates = zeros(Float64, samples.n_qois)
    for j in 1:samples.n_qois
        for lvl in 1:samples.n_levels
            estimates[j] += mean(samples.corrections[lvl][j, :])
        end
    end
    return estimates
end

import Statistics: mean

import PrettyTables
import NCDatasets

function write_mlmc_samples_netcdf(samples::MLMCSamples, path::String)

    NCDatasets.NCDataset(path, "c") do ds
        ds.attrib["n_levels"] = samples.n_levels
        ds.attrib["n_qois"]   = samples.n_qois
        for lvl in 1:samples.n_levels
            ns = size(samples.fine[lvl], 2)
            sdim = "sample_l$(lvl)"
            qdim = "qoi_l$(lvl)"
            NCDatasets.defDim(ds, sdim, ns)
            NCDatasets.defDim(ds, qdim, samples.n_qois)

            vf = NCDatasets.defVar(ds, "fine_l$(lvl)", Float64, (qdim, sdim))
            vc = NCDatasets.defVar(ds, "coarse_l$(lvl)", Float64, (qdim, sdim))
            vd = NCDatasets.defVar(ds, "correction_l$(lvl)", Float64, (qdim, sdim))
            vf[:, :] = samples.fine[lvl]
            vc[:, :] = samples.coarse[lvl]
            vd[:, :] = samples.corrections[lvl]
        end
    end
end

"""
    read_mlmc_samples_netcdf(path::String) -> MLMCSamples

Read an [`MLMCSamples`](@ref) struct from a NetCDF file previously written
by [`mlmc_sample`](@ref).
"""
function read_mlmc_samples_netcdf(path::String)
    NCDatasets.NCDataset(path, "r") do ds
        n_levels = Int(ds.attrib["n_levels"])
        n_qois   = Int(ds.attrib["n_qois"])
        fine   = Vector{Matrix{Float64}}(undef, n_levels)
        coarse = Vector{Matrix{Float64}}(undef, n_levels)
        corr   = Vector{Matrix{Float64}}(undef, n_levels)
        for lvl in 1:n_levels
            fine[lvl]   = Array(ds["fine_l$(lvl)"])
            coarse[lvl] = Array(ds["coarse_l$(lvl)"])
            corr[lvl]   = Array(ds["correction_l$(lvl)"])
        end
        return MLMCSamples(fine, coarse, corr, n_levels, n_qois)
    end
end
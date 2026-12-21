# Choosing the levels of an MLMC hierarchy from a set of candidate levels.
#
# Every candidate level is evaluated on the same parameter samples as the
# reference (finest) level. Since the samples are shared, the variances and
# costs of any hierarchy built from the candidates follow from the stored QoI
# values without new evaluations, so all subsets and orderings can be compared.

"""
    LevelProbe

Result of [`probe_levels`](@ref): the QoI values and costs of every candidate
level on a common set of parameter samples, with the status of each candidate.

Fields:
- `names`: candidate names; `fine` is the index of the reference level.
- `levels`: the level functions (`nothing` for candidates that could not be built).
- `store`: the [`SampleStore`](@ref) with the samples and the evaluations of the
  candidates (by name) on them; it may hold the samples of a warm start too.
- `samples`: the probe samples (indices in `store`): those with an evaluation of
  the reference level, in order.
- `status[i]`: `:active` (still sampled), `:discarded` (dropped because it is in
  no competitive hierarchy; its first samples are kept) or `:infeasible`
  (construction or evaluation failed, or a QoI was not finite).
- `messages[i]`: why a candidate is infeasible or discarded.
- `variance_qoi`: the variance QoI recorded with each evaluation (`nothing`: the
  sum of the squared QoIs).
- `start_cost`: cost of the warm start (spent before the probe), and
  `start_store_cost` the part of it in `store` (to count it once).
- `drawn_cost`: the `draw_cost` of the samples the probe drew (see
  [`probe_levels`](@ref)), part of [`probe_cost`](@ref).
- `ranking`: the settings the probe ranks hierarchies with (`max_levels`,
  `ordering`, `objective`, `tolerance`, `relative_tolerance`, `bias_z`, `scaled`, `nested`, `draw_cost`), from the
  last call of [`probe_levels!`](@ref); the printed probe ranks with them too.
"""
mutable struct LevelProbe
    names::Vector{String}
    levels::Vector{Any}
    fine::Int
    qoi_functions::Vector{Function}
    store::SampleStore
    samples::Vector{Int}
    status::Vector{Symbol}
    messages::Vector{String}
    variance_qoi::Any
    start_cost::Float64
    start_store_cost::Float64
    drawn_cost::Float64
    ranking::NamedTuple
end

# Probe samples candidate i was evaluated on
probe_evaluated(probe::LevelProbe, i) = filter(s -> has_evaluation(probe.store, probe.names[i], s), probe.samples)
probe_nevaluated(probe::LevelProbe, i) = count(s -> has_evaluation(probe.store, probe.names[i], s), probe.samples)
probe_sample_value(probe::LevelProbe, i, s) = sample_values(probe.store, probe.names[i], s)
probe_sample_cost(probe::LevelProbe, i, s) = sample_cost(probe.store, probe.names[i], s)

constructor_pairs(c::AbstractVector{<:Pair}) = [string(k) => v for (k, v) in c]
constructor_pairs(c::NamedTuple) = [string(k) => v for (k, v) in pairs(c)]
constructor_pairs(c::AbstractDict) = [string(k) => v for (k, v) in c]

"""
    probe_levels(setup, constructors, qoi_functions, draw_parameters;
                 fine = last constructor, initial_samples = 8, batch_size = initial_samples,
                 max_samples = 32, max_levels = 4, ordering = :cost, objective = :worst,
                 prune_factor = n -> 1 + 2sqrt(2 / (n - 1)), max_cost_ratio = 1.0,
                 stable_batches = 2, stop_factor = 1.05, tolerance = nothing, bias_z = 2, scaled = false, nested = false,
                 variance_qoi = nothing,
                 keep_outputs = true, warm_start = nothing, cache = nothing, info_level = 1) -> LevelProbe

Probe which candidate levels give the cheapest MLMC hierarchy for the reference
level `fine`.

`constructors` maps names to level constructors (a vector of pairs, a
`NamedTuple` or a dictionary). Each constructor is called as `c(setup)` and must
return a level function `level(params) -> output` like those of
[`mlmc_estimate_adaptive`](@ref), or `nothing` if the candidate is not
available for this setup. A level may return `(output, cost)` to report its own
cost; otherwise the wall-clock time of the evaluation is used. Candidates whose
constructor throws, or whose evaluation throws or gives non-finite QoIs, are
marked infeasible and dropped.

The probe draws samples in batches and evaluates every active candidate on each
sample. After each batch it ranks all hierarchies (see
[`rank_hierarchies`](@ref)) and discards the candidates that appear in no
hierarchy whose score is within `prune_factor(n)` of the best one, `n` being
the number of samples so far (the default allows for the sampling error of the
variances, about `sqrt(2 / (n - 1))` relative). It stops after `max_samples`
samples, when every active candidate is part of the best hierarchy, or when
the choice of hierarchy has settled: the best hierarchies of the previous
`stable_batches - 1` batches, scored again with all samples so far, are each
within a factor `stop_factor` of the best score (`stable_batches = nothing` to
always go on to `max_samples`). The rule compares scores, not hierarchies: two
hierarchies with nearly the same score may swap places from batch to batch,
and either is then a good choice. `stop_factor = 1` asks for a best hierarchy
that is not beaten at all.

The probe is part of the cost of MLMC, and its most expensive candidates are
those that cost about as much as the reference level. A candidate whose mean
cost reaches `max_cost_ratio` times the reference level's, once both have two
samples, is discarded at once, also within a batch: as a correction level it
costs more than a reference sample, and as the coarsest level it would need
about as many samples as plain Monte Carlo. Set `max_cost_ratio = Inf` to keep
such candidates.

Use [`best_hierarchy`](@ref) for the levels of the best hierarchy,
[`hierarchy_statistics`](@ref) to score a hierarchy of your own (to discard or
reorder levels of the suggestion), and [`probe_levels!`](@ref) to continue
sampling, for example after reactivating discarded levels with
[`activate_levels!`](@ref).

`max_levels`, `ordering`, `objective`, `tolerance`, `relative_tolerance`, `bias_z`, `scaled`,
`nested` and `draw_cost` are passed to `rank_hierarchies`; with `scaled = true` the hierarchies
are scored with scaled corrections, with `nested = true` for an estimator whose
levels share samples (see [`hierarchy_statistics`](@ref)). With a `tolerance` (the target RMSE, a number or one per
QoI; or a `relative_tolerance`, a fraction of the mean of each QoI on the reference
level) the probe also considers hierarchies that end below the reference level,
plain Monte Carlo on a coarse level included: a coarse level whose bias against
the reference level is well below the tolerance can be enough on its own. The
reference level is evaluated on every sample regardless, since the bias is
measured against it.

`draw_cost` is the cost of drawing a sample that all levels evaluated on it
share and that is not part of their own costs, e.g. a random field that every
level upscales: in the probe the candidates share one draw per sample, but in
MLMC every new sample pays for it, which makes cheap levels dearer than their
own cost says. It is added to the costs in the ranking (see
[`hierarchy_statistics`](@ref)) and, for the samples the probe draws, to
[`probe_cost`](@ref). Pass the same value to `mlmc_estimate_adaptive`.

With `keep_outputs = true` the level outputs are stored as well as the QoI
values, so that [`mlmc_result`](@ref) can evaluate any `variance_qoi`;
otherwise the `variance_qoi` given here is recorded with every evaluation.
With `cache = path` the probe is saved to `path` after every batch, and a probe
already saved there is loaded and continued (up to `max_samples`) instead of
started again; the constructors must have the same names.

With `warm_start`, an [`MLMCResult`](@ref) of Monte Carlo or MLMC that kept its
samples, the probe starts from its samples that have an evaluation of the
reference level (matched by name): the reference evaluations are reused, and
only the other candidates are evaluated on them (which needs the parameters of
the samples). Evaluations of other candidates in the result are reused too.
The cost of the result counts as cost of the probe (`probe_cost`), shown
separately as `start_cost`.

# Workflow
1. `probe = probe_levels(setup, constructors, qoi_functions, draw_parameters; cache = path)`
2. Inspect `probe` (printed table) or `rank_hierarchies(probe)`; adjust with
   `hierarchy_statistics(probe, names)`, `activate_levels!` + `probe_levels!`.
3. `names, levels = best_hierarchy(probe)` (or your own `names`, with
   `hierarchy_levels(probe, names)`).
4. `start = mlmc_result(probe, names; variance_qoi)` and
   `result = mlmc_estimate_adaptive(levels, qoi_functions, draw_parameters; warm_start = start, variance_qoi, ...)`:
   the probe samples, split among the levels (or, with `nested = true` in both
   calls, used on every level), replace the warm-up, and
   `result.cost` includes the probe (`result.warm_start_cost`). `result` can
   in turn be the `warm_start` of a further run, e.g. with a tighter tolerance.
"""
function probe_levels(
    setup,
    constructors,
    qoi_functions::AbstractVector{<:Function},
    draw_parameters::Function;
    fine = nothing,
    initial_samples::Int = 8,
    info_level::Int = 1,
    keep_outputs::Bool = true,
    variance_qoi = nothing,
    warm_start::Union{Nothing, MLMCResult} = nothing,
    cache::Union{Nothing, AbstractString} = nothing,
    kwargs...,
)
    pairs_ = constructor_pairs(constructors)
    names = first.(pairs_)
    if !isnothing(cache) && isfile(cache)
        probe = load_probe(cache; setup, constructors, qoi_functions)
        probe.variance_qoi = variance_qoi
        isnothing(warm_start) || @warn "Level probe: continuing the cached probe in $cache, warm_start is not used"
        info_level > 0 && @info "Level probe: continuing the cached probe in $cache ($(length(probe.samples)) samples)"
        return probe_levels!(probe, draw_parameters; batch = initial_samples, info_level, cache, kwargs...)
    end
    n = length(names)
    fine_index = isnothing(fine) ? n : findfirst(==(string(fine)), names)
    isnothing(fine_index) && throw(ArgumentError("fine level $fine is not among the constructors"))
    levels = Vector{Any}(undef, n)
    status = fill(:active, n)
    messages = fill("", n)
    for (i, (name, constructor)) in enumerate(pairs_)
        try
            levels[i] = constructor(setup)
            if isnothing(levels[i])
                status[i] = :infeasible
                messages[i] = "not available for this setup"
            end
        catch err
            i == fine_index && rethrow()
            levels[i] = nothing
            status[i] = :infeasible
            messages[i] = "construction failed: " * sprint(showerror, err)
        end
        info_level > 1 && @info "Level $name: $(status[i]) $(messages[i])"
    end
    isnothing(levels[fine_index]) && throw(ArgumentError("the fine level is not available for this setup"))
    if isnothing(warm_start)
        store = SampleStore(; keep_params = true, keep_outputs)
    else
        isnothing(warm_start.store) && throw(ArgumentError("warm_start kept no samples (keep_samples = false)"))
        store = deepcopy(warm_start.store)
        store.keep_outputs = keep_outputs
    end
    samples = filter(s -> has_evaluation(store, names[fine_index], s), 1:length(store))
    if !isnothing(warm_start)
        isempty(samples) && throw(ArgumentError(
            "warm_start has no evaluations of the reference level $(names[fine_index]); its levels are $(warm_start.names)"))
        info_level > 0 && @info "Level probe: starting from $(length(samples)) samples of the warm start with the reference level"
    end
    probe = LevelProbe(names, levels, fine_index, collect(qoi_functions), store, samples, status, messages,
        variance_qoi, isnothing(warm_start) ? 0.0 : warm_start.cost, store_cost(store), 0.0, (;))
    return probe_levels!(probe, draw_parameters; batch = initial_samples, info_level, cache, kwargs...)
end

"""
    probe_levels!(probe, draw_parameters; batch = 8, batch_size = batch, max_samples = 32, ...)

Continue a [`LevelProbe`](@ref): draw new samples in batches (the first of
`batch` samples, then of `batch_size`) for the active candidates, pruning after
each batch as in [`probe_levels`](@ref), until the probe holds `max_samples`
samples. Discarded candidates that are reactivated with
[`activate_levels!`](@ref) are first evaluated on the samples they missed.
"""
function probe_levels!(
    probe::LevelProbe,
    draw_parameters::Function;
    batch::Int = 8,
    batch_size::Int = batch,
    max_samples::Int = 32,
    max_levels::Int = 4,
    ordering::Symbol = :cost,
    objective = :worst,
    prune_factor = n -> 1 + 2sqrt(2 / max(n - 1, 1)),
    max_cost_ratio::Real = 1.0,
    stable_batches::Union{Nothing, Int} = 2,
    stop_factor::Real = 1.05,
    tolerance = nothing,
    relative_tolerance = nothing,
    bias_z::Real = 2,
    scaled::Bool = false,
    nested::Bool = false,
    draw_cost::Real = 0.0,
    info_level::Int = 1,
    cache::Union{Nothing, AbstractString} = nothing,
)
    isnothing(stable_batches) || stable_batches >= 1 || throw(ArgumentError("stable_batches must be at least 1"))
    stop_factor >= 1 || throw(ArgumentError("stop_factor must be at least 1"))
    draw_cost >= 0 || throw(ArgumentError("draw_cost must be non-negative"))
    probe.ranking = (; max_levels, ordering, objective, tolerance, relative_tolerance, bias_z, scaled, nested, draw_cost = Float64(draw_cost))
    # Catch up reactivated candidates (and those of a warm start) on the existing samples
    for i in eachindex(probe.names)
        probe.status[i] == :active || continue
        for s in probe.samples
            has_evaluation(probe.store, probe.names[i], s) && continue
            evaluate_level!(probe, i, s) || break
        end
    end
    discard_costly!(probe, max_cost_ratio, info_level)
    if length(probe.samples) >= max_samples
        isnothing(cache) || save_probe(cache, probe)
    end
    best_history = Vector{Vector{Int}}()
    next = min(batch, max_samples - length(probe.samples))
    while next > 0
        for _ in 1:next
            s = add_sample!(probe.store, draw_parameters())
            push!(probe.samples, s)
            probe.drawn_cost += draw_cost
            # Evaluate the fine level first, so that a failure there stops the probe
            for i in vcat(probe.fine, setdiff(eachindex(probe.names), probe.fine))
                probe.status[i] == :active || continue
                ok = evaluate_level!(probe, i, s)
                if !ok && i == probe.fine
                    error("fine level failed: $(probe.messages[i])")
                end
            end
            discard_costly!(probe, max_cost_ratio, info_level)
        end
        ns = length(probe.samples)
        isnothing(cache) || save_probe(cache, probe)
        ranking = rank_hierarchies(probe; max_levels, ordering, objective, tolerance, relative_tolerance, bias_z, scaled,
            nested, draw_cost)
        isempty(ranking) && break
        best = ranking[1]
        factor = prune_factor isa Function ? prune_factor(ns) : prune_factor
        # The reference level stays: the bias of truncated hierarchies is measured against it
        keep = Set{Int}(probe.fine)
        for h in ranking
            h.score >= best.score / factor || break
            union!(keep, h.levels)
        end
        for i in eachindex(probe.names)
            if probe.status[i] == :active && !(i in keep)
                probe.status[i] = :discarded
                probe.messages[i] = "discarded after $ns samples: in no hierarchy within a factor $(round(factor, digits = 2)) of the best score"
            end
        end
        if info_level > 0
            @info "Level probe: $ns samples, best hierarchy $(join(probe.names[best.levels], " → ")) " *
                  "(score $(round(best.score, sigdigits = 3))), active: $(join(probe.names[probe.status .== :active], ", "))"
            flush_output()
        end
        active = findall(==(:active), probe.status)
        issubset(active, best.levels) && break
        push!(best_history, best.levels)
        if !isnothing(stable_batches) && length(best_history) >= stable_batches
            # The best hierarchies of the previous batches, scored with all samples so far
            previous = best_history[(end - stable_batches + 1):(end - 1)]
            scores = [hierarchy_statistics(probe, h; objective, tolerance, relative_tolerance, bias_z, scaled, nested,
                draw_cost).score for h in previous]
            if all(sc -> !isnan(sc) && sc >= best.score / stop_factor, scores)
                if info_level > 0
                    ratios = join(round.(best.score ./ scores, digits = 3), ", ")
                    @info "Level probe: best hierarchies of the last $stable_batches batches within a factor " *
                          "$(round(stop_factor, digits = 3)) of the best score ($ratios), stopping"
                end
                break
            end
        end
        next = min(batch_size, max_samples - ns)
    end
    isnothing(cache) || save_probe(cache, probe)
    info_level > 0 && (show(stdout, MIME"text/plain"(), probe); flush_output())
    return probe
end

# Discard active candidates whose mean cost is at least max_cost_ratio times the
# reference level's, once both have two samples
function discard_costly!(probe::LevelProbe, max_cost_ratio, info_level)
    isfinite(max_cost_ratio) || return probe
    probe_nevaluated(probe, probe.fine) >= 2 || return probe
    c_fine = mean_cost(probe, probe.fine)
    for i in eachindex(probe.names)
        (i == probe.fine || probe.status[i] != :active) && continue
        n = probe_nevaluated(probe, i)
        n < 2 && continue
        ratio = mean_cost(probe, i) / c_fine
        if ratio >= max_cost_ratio
            probe.status[i] = :discarded
            probe.messages[i] = "discarded after $n samples: costs $(round(ratio, digits = 2))× the reference level"
            info_level > 0 && @info "Level probe: $(probe.names[i]) $(probe.messages[i])"
        end
    end
    return probe
end

# Evaluate candidate i on sample s and record the QoIs, variance QoI and cost.
# Returns false and marks the candidate infeasible if the evaluation fails.
function evaluate_level!(probe::LevelProbe, i, s)
    params = sample_params(probe.store, s)
    try
        t0 = time_ns()
        out = probe.levels[i](params)
        cost = (time_ns() - t0) / 1e9
        if out isa Tuple && length(out) == 2 && out[2] isa Real
            out, cost = out[1], Float64(out[2])
        end
        q = Float64[f(out) for f in probe.qoi_functions]
        all(isfinite, q) || error("non-finite QoI values $q")
        v = isnothing(probe.variance_qoi) ? sum(abs2, q) : Float64(probe.variance_qoi(out))
        record!(probe.store, probe.names[i], s, q, v, cost, out)
        return true
    catch err
        err isa InterruptException && rethrow()
        probe.status[i] = :infeasible
        probe.messages[i] = "evaluation failed on sample $s: " * sprint(showerror, err)
        return false
    end
end

"""
    activate_levels!(probe, names)

Mark discarded candidates as active again, so that [`probe_levels!`](@ref)
samples them.
"""
function activate_levels!(probe::LevelProbe, names)
    for name in names
        i = level_index(probe, name)
        probe.status[i] == :infeasible && throw(ArgumentError("level $name is infeasible"))
        probe.status[i] = :active
        probe.messages[i] = ""
    end
    return probe
end

level_index(probe::LevelProbe, i::Integer) = i
function level_index(probe::LevelProbe, name)
    i = findfirst(==(string(name)), probe.names)
    isnothing(i) && throw(ArgumentError("no level named $name"))
    return i
end

# Candidate indices of a hierarchy (coarsest first). It ends at the reference
# level, or below it for a truncated hierarchy (biased towards its top level)
function hierarchy_indices(probe::LevelProbe, names)
    idx = [level_index(probe, h) for h in names]
    isempty(idx) && throw(ArgumentError("empty hierarchy"))
    allunique(idx) || throw(ArgumentError("a level appears twice in $(probe.names[idx])"))
    probe.fine in idx[1:(end - 1)] && throw(ArgumentError("the reference level can only be the top level"))
    return idx
end

function mean_cost(probe::LevelProbe, i)
    ss = probe_evaluated(probe, i)
    return sum(s -> probe_sample_cost(probe, i, s), ss) / length(ss)
end

"""
    hierarchy_statistics(probe, hierarchy; objective = :worst, tolerance = nothing, relative_tolerance = nothing,
                         bias_z = 2, scaled = false, nested = false, draw_cost = 0)

Statistics of the MLMC hierarchy `hierarchy` (candidate names or indices,
coarsest first), estimated on the probe samples that all its levels and the
reference level share. A hierarchy of one level is plain Monte Carlo on it.

The hierarchy should end at the reference level. One that ends below it
(truncated; plain Monte Carlo on a coarse level is the one-level case)
estimates the mean of its top level, which is biased against the reference
level by `δ = E[Q_top - Q_fine]`. For a target RMSE `ε` its variance must then
be at most `ε² - δ²`, so its work is that of the untruncated case times
`ε² / (ε² - δ²)`, and it is useless if `|δ| ≥ ε`. The bias is estimated from the
probe samples, and taken as `|mean| + bias_z` standard errors to allow for the
error of the estimate. Truncated hierarchies need a `tolerance` (a number, or
one per QoI, `Inf` for QoIs without a target) or a `relative_tolerance` (as
`tolerance`, but a fraction of the mean of each QoI on the reference level over
the probe samples, so `0.01` is an RMSE of 1 % of the QoI); without either their
speed-up is `NaN`.

With `scaled = true` the corrections are scaled, `w_l Q_l - w_{l-1} Q_{l-1}`,
with the [`regression_weights`](@ref) estimated on the same samples (as in
multifidelity Monte Carlo): a level that is strongly correlated with the
reference level but reacts more or less strongly to the inputs is then still
useful, since only `1 - ρ²` of the variance remains in its correction.

With `nested = true` the work is that of the estimator whose levels share
samples (see `nested` in [`mlmc_estimate_adaptive`](@ref)): `costs` are those of
the levels alone and `variances` the coefficients `D_l = V_l + 2 Σ_{m>l} Cov(Δ_l, Δ_m)`
of the contributions `Δ_l` of the levels, with the work of the nested
allocation.

Returns a named tuple with
- `levels`, `names`, `samples`, `top` (index of the top level);
- `weights[l, j]`: the level weights (all 1 unless `scaled`);
- `costs[l]`: cost of a sample on level `l` (both levels of the pair for `l > 1`),
  with `draw_cost` (the draw shared by the levels of a sample) added: to
  every level, or with `nested` to the first level, which every sample includes;
- `variances[l, j]`: variance of QoI `j` on the first level and of its
  corrections `Q_l - Q_{l-1}` on the others (weighted if `scaled`);
- `bias[l, j]`: mean of `Q_l - Q_fine`;
- `tolerance[j]`: the target RMSE of QoI `j` used for truncated hierarchies (`NaN`
  without one), in the unit of the QoI also when given as `relative_tolerance`;
- `bias_bound[j]`: the bias of the estimator used for the work: 0 if the
  hierarchy ends at the reference level, `|bias[end, j]| + bias_z · se`
  otherwise;
- `work[j]`: the MLMC work `(Σ_l sqrt(V_lj C_l))²` per unit squared tolerance,
  times `ε² / (ε² - δ²)` for a truncated hierarchy (`Inf` if `δ ≥ ε`);
- `speedup[j]`: work of plain Monte Carlo on the reference level, `V_fj C_fine`,
  over `work[j]`;
- `score`: the speed-ups combined by `objective`: `:worst` (the smallest, i.e. the
  speed-up when every QoI is to be estimated to a tolerance proportional to its
  standard deviation), `:mean` (geometric mean), or a function of the speed-up
  vector. QoIs without variance on the reference level are left out.
"""
function hierarchy_statistics(probe::LevelProbe, hierarchy; objective = :worst, tolerance = nothing,
        relative_tolerance = nothing, bias_z::Real = 2,
        scaled::Bool = false, nested::Bool = false, draw_cost::Real = 0.0)
    idx = hierarchy_indices(probe, hierarchy)
    any(i -> probe.status[i] == :infeasible, idx) && throw(ArgumentError("hierarchy contains infeasible levels"))
    needed = union(idx, [probe.fine])
    S = filter(s -> all(i -> has_evaluation(probe.store, probe.names[i], s), needed), probe.samples)
    ns = length(S)
    ns >= 2 || throw(ArgumentError("the levels $(probe.names[needed]) share $ns probe samples, need at least 2"))
    nq = length(probe_sample_value(probe, probe.fine, first(S)))
    Q(i, j) = [probe_sample_value(probe, i, s)[j] for s in S]
    c = [sum(s -> probe_sample_cost(probe, i, s), S) / ns for i in idx]
    c_fine = sum(s -> probe_sample_cost(probe, probe.fine, s), S) / ns + draw_cost
    costs = nested ? copy(c) : [l == 1 ? c[1] : c[l] + c[l - 1] for l in eachindex(idx)]
    nested ? (costs[1] += draw_cost) : (costs .+= draw_cost)
    L = length(idx)
    weights = ones(L, nq)
    if scaled && L > 1
        rw = regression_weights(probe.store, probe.names[idx], S)
        for l in 1:L, j in 1:nq
            weights[l, j] = rw[l][j]
        end
    end
    variances = zeros(L, nq)
    bias = zeros(L, nq)
    bias_bound = zeros(nq)
    truncated = idx[end] != probe.fine
    isnothing(tolerance) || isnothing(relative_tolerance) ||
        throw(ArgumentError("give tolerance or relative_tolerance, not both"))
    qoi_tolerances(t, name) = isnothing(t) ? fill(NaN, nq) : t isa Real ? fill(Float64(t), nq) :
        length(t) == nq ? Float64.(t) : throw(ArgumentError("$name must be a number or have one entry per QoI"))
    tol = qoi_tolerances(tolerance, "tolerance")
    if !isnothing(relative_tolerance)
        rel = qoi_tolerances(relative_tolerance, "relative_tolerance")
        tol = [rel[j] * abs(sum(Q(probe.fine, j)) / ns) for j in 1:nq]
    end
    for j in 1:nq
        qf = Q(probe.fine, j)
        Δ = [l == 1 ? weights[1, j] .* Q(i, j) : weights[l, j] .* Q(i, j) .- weights[l - 1, j] .* Q(idx[l - 1], j)
             for (l, i) in enumerate(idx)]
        for (l, i) in enumerate(idx)
            variances[l, j] = sample_var(Δ[l])
            nested && (variances[l, j] += 2 * sum((sample_cov(Δ[l], Δ[m]) for m in (l + 1):L); init = 0.0))
            bias[l, j] = sum(Q(i, j) .- qf) / ns
        end
        if truncated
            bias_bound[j] = abs(bias[end, j]) + bias_z * sqrt(sample_var(Q(idx[end], j) .- qf) / ns)
        end
    end
    work = nested ? [nested_work(variances[:, j], costs) for j in 1:nq] :
           [sum(sqrt.(variances[:, j] .* costs))^2 for j in 1:nq]
    if truncated
        for j in 1:nq
            ε = tol[j]
            work[j] = isnan(ε) ? NaN : isinf(ε) ? work[j] : bias_bound[j] >= ε ? Inf : work[j] * ε^2 / (ε^2 - bias_bound[j]^2)
        end
    end
    vf = [sample_var(Q(probe.fine, j)) for j in 1:nq]
    speedup = [vf[j] > 0 ? vf[j] * c_fine / max(work[j], eps()) : NaN for j in 1:nq]
    s = filter(!isnan, speedup)
    score = isempty(s) ? NaN :
        objective === :worst ? minimum(s) :
        objective === :mean ? exp(sum(log, max.(s, eps())) / length(s)) :
        objective isa Function ? objective(speedup) :
        throw(ArgumentError("objective must be :worst, :mean or a function"))
    return (levels = idx, names = probe.names[idx], samples = ns, top = idx[end], weights = weights, costs = costs,
        variances = variances, bias = bias, bias_bound = bias_bound, tolerance = tol, work = work, speedup = speedup, score = score)
end

"""
    rank_hierarchies(probe; max_levels = 4, ordering = :cost, objective = :worst,
                     include_discarded = false, tolerance = nothing, relative_tolerance = nothing, bias_z = 2, scaled = false,
                     nested = false, draw_cost = 0)

All hierarchies of at most `max_levels` levels built from the active
candidates (and the discarded ones if `include_discarded`), sorted by
decreasing score (see [`hierarchy_statistics`](@ref)). They end at the
reference level; with a `tolerance` or `relative_tolerance` also below it (truncated hierarchies,
including plain Monte Carlo on each coarse level), whose bias against the
reference level then counts in their work. With `ordering = :cost` the levels
of a hierarchy are ordered by increasing mean cost; with `ordering = :any`
every ordering is tried. Plain Monte Carlo on the reference level is always
included. With `scaled = true` the hierarchies are scored with scaled corrections,
with `nested = true` for levels that share samples.
"""
function rank_hierarchies(probe::LevelProbe; max_levels::Int = 4, ordering::Symbol = :cost,
        objective = :worst, include_discarded::Bool = false, tolerance = nothing, relative_tolerance = nothing,
        bias_z::Real = 2, scaled::Bool = false,
        nested::Bool = false, draw_cost::Real = 0.0)
    ok = include_discarded ? (s -> s != :infeasible) : (s -> s == :active)
    cand = [i for i in eachindex(probe.names) if i != probe.fine && ok(probe.status[i]) && probe_nevaluated(probe, i) > 0]
    sort!(cand, by = i -> mean_cost(probe, i))
    orderings(subset) = ordering === :cost ? [subset] : ordering === :any ? index_permutations(subset) :
        throw(ArgumentError("ordering must be :cost or :any"))
    sequences = Vector{Vector{Int}}([[probe.fine]])
    for k in 1:min(max_levels - 1, length(cand)), subset in index_combinations(cand, k), seq in orderings(subset)
        push!(sequences, vcat(seq, probe.fine))
    end
    if !isnothing(tolerance) || !isnothing(relative_tolerance)
        for k in 1:min(max_levels, length(cand)), subset in index_combinations(cand, k), seq in orderings(subset)
            push!(sequences, seq)
        end
    end
    ranking = [hierarchy_statistics(probe, seq; objective, tolerance, relative_tolerance, bias_z, scaled, nested, draw_cost)
               for seq in sequences]
    filter!(h -> !isnan(h.score), ranking)
    sort!(ranking, by = h -> -h.score)
    return ranking
end

function index_combinations(v, k)
    k == 0 && return [eltype(v)[]]
    length(v) < k && return Vector{eltype(v)}[]
    with = [vcat(v[1], c) for c in index_combinations(v[2:end], k - 1)]
    return vcat(with, index_combinations(v[2:end], k))
end

function index_permutations(v)
    length(v) <= 1 && return [copy(v)]
    return [vcat(v[i], p) for i in eachindex(v) for p in index_permutations(deleteat!(copy(v), i))]
end

"""
    best_hierarchy(probe; kwargs...) -> (names, levels)

Names and level functions of the best hierarchy of `probe` (coarsest first),
ready for [`mlmc_estimate_adaptive`](@ref) (or [`mc_estimate_adaptive`](@ref)
for a single level). Keyword arguments are passed to
[`rank_hierarchies`](@ref); with a `tolerance` or `relative_tolerance` the best hierarchy may end below
the reference level (see [`hierarchy_statistics`](@ref) for its bias).
"""
function best_hierarchy(probe::LevelProbe; kwargs...)
    best = first(rank_hierarchies(probe; kwargs...))
    return best.names, hierarchy_levels(probe, best.names)
end

"""
    hierarchy_levels(probe, names) -> Vector{Function}

Level functions of the candidates `names`.
"""
function hierarchy_levels(probe::LevelProbe, names)
    idx = hierarchy_indices(probe, names)
    any(i -> !(probe.levels[i] isa Function), idx) &&
        throw(ArgumentError("level functions missing; load the probe with its setup and constructors"))
    return Function[probe.levels[i] for i in idx]
end

"""
    save_probe(path, probe)

Save the data of a [`LevelProbe`](@ref) (names, status, the sample store) with
`Serialization`. The level and QoI functions are not saved; [`load_probe`](@ref)
rebuilds them.
"""
function save_probe(path::AbstractString, probe::LevelProbe)
    data = (format = 2, names = probe.names, fine = probe.fine, store = probe.store, samples = probe.samples,
        status = probe.status, messages = probe.messages, start_cost = probe.start_cost,
        start_store_cost = probe.start_store_cost, drawn_cost = probe.drawn_cost, ranking = saved_ranking(probe.ranking))
    mkpath(dirname(abspath(path)))
    tmp = path * ".tmp"
    Serialization.serialize(tmp, data)
    mv(tmp, path; force = true)
    return path
end

"""
    load_probe(path; setup = nothing, constructors = nothing, qoi_functions = Function[])

Load a probe saved with [`save_probe`](@ref). With `setup` and `constructors`
(the same names as when the probe was made) the level functions of the
candidates that are not infeasible are built again, so the probe can be
continued with [`probe_levels!`](@ref) and its levels used for MLMC. Without
them the probe holds only data: enough for ranking, statistics and
[`mlmc_result`](@ref). Probes saved before the sample store (per-candidate
arrays) are converted; their variance QoI is the sum of the squared QoIs.
"""
function load_probe(path::AbstractString; setup = nothing, constructors = nothing, qoi_functions = Function[])
    d = Serialization.deserialize(path)
    levels = Any[nothing for _ in d.names]
    if !isnothing(constructors)
        cpairs = constructor_pairs(constructors)
        first.(cpairs) == d.names || throw(ArgumentError(
            "the cached probe in $path has levels $(d.names), the constructors $(first.(cpairs)); delete the cache or use the same constructors"))
        for (i, (_, c)) in enumerate(cpairs)
            d.status[i] == :infeasible && continue
            levels[i] = c(setup)
        end
    end
    if haskey(d, :store)
        store, samples, start_cost, start_store_cost = d.store, d.samples, d.start_cost, d.start_store_cost
    else
        # Per-candidate arrays: candidate i on samples 1:length(values[i])
        store = SampleStore(; keep_params = true, keep_outputs = d.keep_outputs)
        foreach(p -> add_sample!(store, p), d.params)
        for (i, name) in enumerate(d.names), s in eachindex(d.values[i])
            out = d.keep_outputs && length(d.outputs[i]) >= s ? d.outputs[i][s] : nothing
            record!(store, name, s, d.values[i][s], sum(abs2, d.values[i][s]), d.costs[i][s], out)
        end
        samples, start_cost, start_store_cost = collect(1:length(d.params)), 0.0, 0.0
    end
    ranking = haskey(d, :ranking) ? d.ranking : (;)
    drawn_cost = haskey(d, :drawn_cost) ? d.drawn_cost : 0.0
    return LevelProbe(d.names, levels, d.fine, collect(qoi_functions), store, samples, d.status, d.messages,
        nothing, start_cost, start_store_cost, drawn_cost, ranking)
end

# Ranking settings to save: a function objective (often a closure in a script)
# is left out, since it may not deserialize in another session
saved_ranking(r::NamedTuple) = haskey(r, :objective) && !(r.objective isa Symbol) ? Base.structdiff(r, (; objective = nothing)) : r

"""
    mlmc_result(probe, names; variance_qoi = nothing, split = :equal, scaled = false, nested = false) -> MLMCResult

The MLMC estimator on the hierarchy `names` (coarsest first; one level for
plain Monte Carlo) that the probe samples give, as an [`MLMCResult`](@ref) like
that of [`mlmc_estimate_adaptive`](@ref). Pass it as `warm_start` to
`mlmc_estimate_adaptive` (or `mc_estimate_adaptive`) to continue from the probe
samples instead of a warm-up. Stored samples from the probe's own warm start
that fit a level of the hierarchy are used too.

Its `cost` is the whole cost of the probe ([`probe_cost`](@ref)): every
candidate on every sample, not only the samples the estimator uses, since that
is what was spent to get here. A run started from it reports this as its
`warm_start_cost`.

In the probe every level was evaluated on the same samples, but the levels of
an MLMC estimator need independent samples. The common samples are therefore
split among the levels: sample `s` is used only for the level it is assigned
to (the QoIs of the coarsest level, or the corrections between a level and the
one below). With `split = :equal` the samples are dealt out in turn; with
`split = :optimal` in proportion to the optimal MLMC allocation `√(V_l / C_l)`
of the `variance_qoi` estimated from all probe samples, with at least 2 per
level. The costs use all the samples, since they need no independence.

With `nested = true` the samples are not split: every probe sample enters
every level of the hierarchy (see `nested` in [`mlmc_estimate_adaptive`](@ref)),
so no probe evaluation is left unused. Continue it with `nested = true`.

With `scaled = true` the result uses scaled corrections, with
[`regression_weights`](@ref) estimated from the probe samples that all its
levels share; a run continued from it keeps them. The weights are estimated on
the samples the estimator also uses, which biases it by `O(1/n)` for `n` probe
samples, small next to its statistical error.

`variance_qoi` is a function of the level output, as in
[`mlmc_estimate_adaptive`](@ref), and needs a probe that kept its outputs;
without it the variance QoI recorded by the probe is used (its `variance_qoi`,
or the sum of the squared QoIs).
"""
function mlmc_result(probe::LevelProbe, names; variance_qoi = nothing, split::Symbol = :equal, scaled::Bool = false,
        nested::Bool = false)
    idx = hierarchy_indices(probe, names)
    any(i -> probe.status[i] == :infeasible, idx) && throw(ArgumentError("hierarchy contains infeasible levels"))
    L = length(idx)
    ns = count(s -> all(i -> has_evaluation(probe.store, probe.names[i], s), idx), probe.samples)
    needed = nested ? 2 : 2L
    ns >= needed || throw(ArgumentError("need at least $needed common samples for $L levels, the probe has $ns"))
    if !isnothing(variance_qoi) && !probe.store.keep_outputs
        throw(ArgumentError("variance_qoi needs the level outputs; probe with keep_outputs = true, or give the probe the variance_qoi"))
    end
    S = filter(s -> all(i -> has_evaluation(probe.store, probe.names[i], s), idx), probe.samples)
    weights = scaled && L > 1 ? regression_weights(probe.store, probe.names[idx], S; variance_qoi) : nothing
    return MLMCResult(deepcopy(probe.store), probe.names[idx]; split, variance_qoi, cost = probe_cost(probe), weights,
        nested)
end

"""
    probe_cost(probe)

Total cost of the probe: the sum of the costs of all evaluations of all
candidates, discarded ones included, and the cost of the warm start it was
started from (`probe.start_cost`), and the `draw_cost` of the samples it drew
(`probe.drawn_cost`).
"""
probe_cost(probe::LevelProbe) = probe.start_cost + store_cost(probe.store) - probe.start_store_cost + probe.drawn_cost

function Base.show(io::IO, ::MIME"text/plain", probe::LevelProbe; top::Int = 5, kwargs...)
    ns = length(probe.samples)
    nq = ns == 0 ? 0 : length(probe_sample_value(probe, probe.fine, first(probe.samples)))
    start = probe.start_cost > 0 ? " (warm start $(round(probe.start_cost, sigdigits = 4)))" : ""
    println(io, "LevelProbe: $(length(probe.names)) candidate levels, $ns samples, $nq QoIs, reference $(probe.names[probe.fine]), ",
        "total cost $(round(probe_cost(probe), sigdigits = 4))$start")
    rows = Matrix{Any}(undef, length(probe.names), 6)
    for i in eachindex(probe.names)
        ss = probe_evaluated(probe, i)
        rows[i, 1] = probe.names[i]
        rows[i, 2] = probe.status[i]
        rows[i, 3] = length(ss)
        rows[i, 4] = isempty(ss) ? "" : round(mean_cost(probe, i), sigdigits = 3)
        rows[i, 5] = round(sum((probe_sample_cost(probe, i, s) for s in ss); init = 0.0), sigdigits = 3)
        rows[i, 6] = probe.messages[i]
    end
    PrettyTables.pretty_table(io, rows; column_labels = ["Level", "Status", "Samples", "Mean cost", "Total cost", "Note"],
        alignment = :l, fit_table_in_display_horizontally = false, fit_table_in_display_vertically = false)
    settings = merge(probe.ranking, kwargs)
    ranking = rank_hierarchies(probe; settings...)
    isempty(ranking) && return
    rows = Matrix{Any}(undef, min(top, length(ranking)), 4)
    for (r, h) in enumerate(ranking[1:size(rows, 1)])
        rows[r, 1] = join(h.names, " → ")
        rows[r, 2] = round(h.score, sigdigits = 3)
        rows[r, 3] = join(round.(h.speedup, sigdigits = 3), ", ")
        rows[r, 4] = h.samples
    end
    println(io, "Best hierarchies (speed-up over Monte Carlo on the reference level; ", describe_ranking(settings), "):")
    PrettyTables.pretty_table(io, rows; column_labels = ["Hierarchy", "Score", "Speed-up per QoI", "Samples"],
        alignment = :l, fit_table_in_display_horizontally = false, fit_table_in_display_vertically = false)
end

function describe_ranking(r)
    obj = get(r, :objective, :worst)
    parts = ["objective " * (obj isa Symbol ? string(obj) : "custom")]
    push!(parts, get(r, :scaled, false) ? "scaled" : "unscaled")
    push!(parts, get(r, :nested, false) ? "nested" : "independent levels")
    sc = get(r, :draw_cost, 0.0)
    sc > 0 && push!(parts, "draw cost $(round(sc, sigdigits = 3))")
    tol = get(r, :tolerance, nothing)
    isnothing(tol) || push!(parts, "tolerance " * string(tol isa Real ? round(tol, sigdigits = 3) : round.(tol, sigdigits = 3)))
    rel = get(r, :relative_tolerance, nothing)
    isnothing(rel) || push!(parts, "relative tolerance " * string(rel isa Real ? round(rel, sigdigits = 3) : round.(rel, sigdigits = 3)))
    return join(parts, ", ")
end

Base.show(io::IO, probe::LevelProbe) = print(io, "LevelProbe($(length(probe.names)) levels, $(length(probe.samples)) samples)")

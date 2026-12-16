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
- `values[i][s]`: QoI values of candidate `i` on sample `s`.
- `costs[i][s]`: cost of candidate `i` on sample `s`.
- `status[i]`: `:active` (still sampled), `:discarded` (dropped because it is in
  no competitive hierarchy; its first samples are kept) or `:infeasible`
  (construction or evaluation failed, or a QoI was not finite).
- `messages[i]`: why a candidate is infeasible or discarded.
- `params`: the parameter samples.
"""
mutable struct LevelProbe
    names::Vector{String}
    levels::Vector{Any}
    fine::Int
    qoi_functions::Vector{Function}
    values::Vector{Vector{Vector{Float64}}}
    costs::Vector{Vector{Float64}}
    status::Vector{Symbol}
    messages::Vector{String}
    params::Vector{Any}
end

_constructor_pairs(c::AbstractVector{<:Pair}) = [string(k) => v for (k, v) in c]
_constructor_pairs(c::NamedTuple) = [string(k) => v for (k, v) in pairs(c)]
_constructor_pairs(c::AbstractDict) = [string(k) => v for (k, v) in c]

"""
    probe_levels(setup, constructors, qoi_functions, draw_parameters;
                 fine = last constructor, initial_samples = 8, batch_size = initial_samples,
                 max_samples = 32, max_levels = 4, ordering = :cost, objective = :worst,
                 prune_factor = n -> 1 + 2sqrt(2 / (n - 1)), info_level = 1) -> LevelProbe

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
samples, or when every active candidate is part of the best hierarchy.

Use [`best_hierarchy`](@ref) for the levels of the best hierarchy,
[`hierarchy_statistics`](@ref) to score a hierarchy of your own (to discard or
reorder levels of the suggestion), and [`probe_levels!`](@ref) to continue
sampling, for example after reactivating discarded levels with
[`activate_levels!`](@ref).

`max_levels`, `ordering` and `objective` are passed to `rank_hierarchies`.
"""
function probe_levels(
    setup,
    constructors,
    qoi_functions::AbstractVector{<:Function},
    draw_parameters::Function;
    fine = nothing,
    initial_samples::Int = 8,
    info_level::Int = 1,
    kwargs...,
)
    pairs_ = _constructor_pairs(constructors)
    names = first.(pairs_)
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
    probe = LevelProbe(names, levels, fine_index, collect(qoi_functions),
        [Vector{Float64}[] for _ in 1:n], [Float64[] for _ in 1:n], status, messages, Any[])
    return probe_levels!(probe, draw_parameters; batch = initial_samples, info_level, kwargs...)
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
    info_level::Int = 1,
)
    # Catch up reactivated candidates on the existing samples
    for i in eachindex(probe.names)
        probe.status[i] == :active || continue
        for s in (length(probe.values[i]) + 1):length(probe.params)
            _evaluate!(probe, i, probe.params[s]) || break
        end
    end
    next = min(batch, max_samples - length(probe.params))
    while next > 0
        for _ in 1:next
            params = draw_parameters()
            push!(probe.params, params)
            # Evaluate the fine level first, so that a failure there stops the probe
            for i in vcat(probe.fine, setdiff(eachindex(probe.names), probe.fine))
                probe.status[i] == :active || continue
                ok = _evaluate!(probe, i, params)
                if !ok && i == probe.fine
                    error("fine level failed: $(probe.messages[i])")
                end
            end
        end
        ns = length(probe.params)
        ranking = rank_hierarchies(probe; max_levels, ordering, objective)
        isempty(ranking) && break
        best = ranking[1]
        factor = prune_factor isa Function ? prune_factor(ns) : prune_factor
        keep = Set{Int}()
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
        end
        active = findall(==(:active), probe.status)
        issubset(active, best.levels) && break
        next = min(batch_size, max_samples - ns)
    end
    info_level > 0 && show(stdout, MIME"text/plain"(), probe)
    return probe
end

# Evaluate candidate i on params and store the QoIs and cost. Returns false and
# marks the candidate infeasible if the evaluation fails.
function _evaluate!(probe::LevelProbe, i, params)
    try
        t0 = time_ns()
        out = probe.levels[i](params)
        cost = (time_ns() - t0) / 1e9
        if out isa Tuple && length(out) == 2 && out[2] isa Real
            out, cost = out[1], Float64(out[2])
        end
        q = Float64[f(out) for f in probe.qoi_functions]
        all(isfinite, q) || error("non-finite QoI values $q")
        push!(probe.values[i], q)
        push!(probe.costs[i], cost)
        return true
    catch err
        err isa InterruptException && rethrow()
        probe.status[i] = :infeasible
        probe.messages[i] = "evaluation failed on sample $(length(probe.values[i]) + 1): " * sprint(showerror, err)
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
        i = _level_index(probe, name)
        probe.status[i] == :infeasible && throw(ArgumentError("level $name is infeasible"))
        probe.status[i] = :active
        probe.messages[i] = ""
    end
    return probe
end

_level_index(probe::LevelProbe, i::Integer) = i
function _level_index(probe::LevelProbe, name)
    i = findfirst(==(string(name)), probe.names)
    isnothing(i) && throw(ArgumentError("no level named $name"))
    return i
end

mean_cost(probe::LevelProbe, i) = sum(probe.costs[i]) / length(probe.costs[i])

_var(x) = length(x) < 2 ? 0.0 : (m = sum(x) / length(x); sum(abs2, x .- m) / (length(x) - 1))

"""
    hierarchy_statistics(probe, hierarchy; objective = :worst)

Statistics of the MLMC hierarchy `hierarchy` (candidate names or indices,
coarsest first). The reference level is appended if it is not the last entry.
Only the samples that all its levels share are used.

Returns a named tuple with
- `levels`, `names`, `samples`;
- `costs[l]`: cost of a sample on level `l` (both levels of the pair for `l > 1`);
- `variances[l, j]`: variance of QoI `j` on the first level and of its
  corrections `Q_l - Q_{l-1}` on the others;
- `bias[l, j]`: mean of `Q_l - Q_fine` (only a diagnostic: the MLMC estimator is
  unbiased with respect to the reference level);
- `work[j]`: the MLMC work `(Σ_l sqrt(V_lj C_l))²` per unit squared tolerance;
- `speedup[j]`: work of plain Monte Carlo on the reference level, `V_fj C_fine`,
  over `work[j]`;
- `score`: the speed-ups combined by `objective`: `:worst` (the smallest, i.e. the
  speed-up when every QoI is to be estimated to a tolerance proportional to its
  standard deviation), `:mean` (geometric mean), or a function of the speed-up
  vector. QoIs without variance on the reference level are left out.
"""
function hierarchy_statistics(probe::LevelProbe, hierarchy; objective = :worst)
    idx = [_level_index(probe, h) for h in hierarchy]
    (isempty(idx) || idx[end] != probe.fine) && push!(idx, probe.fine)
    allunique(idx) || throw(ArgumentError("a level appears twice in $(probe.names[idx])"))
    any(i -> probe.status[i] == :infeasible, idx) && throw(ArgumentError("hierarchy contains infeasible levels"))
    ns = minimum(i -> length(probe.values[i]), idx)
    nq = length(probe.qoi_functions)
    Q(i, j) = [probe.values[i][s][j] for s in 1:ns]
    c = [sum(probe.costs[i][1:ns]) / ns for i in idx]
    costs = [l == 1 ? c[1] : c[l] + c[l - 1] for l in eachindex(idx)]
    variances = zeros(length(idx), nq)
    bias = zeros(length(idx), nq)
    for j in 1:nq
        qf = Q(probe.fine, j)
        for (l, i) in enumerate(idx)
            q = Q(i, j)
            variances[l, j] = l == 1 ? _var(q) : _var(q .- Q(idx[l - 1], j))
            bias[l, j] = sum(q .- qf) / ns
        end
    end
    work = [sum(sqrt.(variances[:, j] .* costs))^2 for j in 1:nq]
    vf = [_var(Q(probe.fine, j)) for j in 1:nq]
    speedup = [vf[j] > 0 ? vf[j] * c[end] / max(work[j], eps()) : NaN for j in 1:nq]
    s = filter(isfinite, speedup)
    score = isempty(s) ? NaN :
        objective === :worst ? minimum(s) :
        objective === :mean ? exp(sum(log, s) / length(s)) :
        objective isa Function ? objective(speedup) :
        throw(ArgumentError("objective must be :worst, :mean or a function"))
    return (levels = idx, names = probe.names[idx], samples = ns, costs = costs,
        variances = variances, bias = bias, work = work, speedup = speedup, score = score)
end

"""
    rank_hierarchies(probe; max_levels = 4, ordering = :cost, objective = :worst,
                     include_discarded = false)

All hierarchies of at most `max_levels` levels that end at the reference level,
built from the active candidates (and the discarded ones if
`include_discarded`), sorted by decreasing score (see
[`hierarchy_statistics`](@ref)). With `ordering = :cost` the levels of a
hierarchy are ordered by increasing mean cost; with `ordering = :any` every
ordering is tried.
"""
function rank_hierarchies(probe::LevelProbe; max_levels::Int = 4, ordering::Symbol = :cost,
        objective = :worst, include_discarded::Bool = false)
    ok = include_discarded ? (s -> s != :infeasible) : (s -> s == :active)
    cand = [i for i in eachindex(probe.names) if i != probe.fine && ok(probe.status[i]) && !isempty(probe.values[i])]
    sort!(cand, by = i -> mean_cost(probe, i))
    sequences = Vector{Vector{Int}}([Int[]])
    for k in 1:min(max_levels - 1, length(cand))
        for subset in _combinations(cand, k)
            if ordering === :cost
                push!(sequences, subset)
            elseif ordering === :any
                append!(sequences, _permutations(subset))
            else
                throw(ArgumentError("ordering must be :cost or :any"))
            end
        end
    end
    ranking = [hierarchy_statistics(probe, seq; objective) for seq in sequences]
    filter!(h -> isfinite(h.score), ranking)
    sort!(ranking, by = h -> -h.score)
    return ranking
end

function _combinations(v, k)
    k == 0 && return [eltype(v)[]]
    length(v) < k && return Vector{eltype(v)}[]
    with = [vcat(v[1], c) for c in _combinations(v[2:end], k - 1)]
    return vcat(with, _combinations(v[2:end], k))
end

function _permutations(v)
    length(v) <= 1 && return [copy(v)]
    return [vcat(v[i], p) for i in eachindex(v) for p in _permutations(deleteat!(copy(v), i))]
end

"""
    best_hierarchy(probe; kwargs...) -> (names, levels)

Names and level functions of the best hierarchy of `probe` (coarsest first,
ending at the reference level), ready for [`mlmc_estimate_adaptive`](@ref).
Keyword arguments are passed to [`rank_hierarchies`](@ref).
"""
function best_hierarchy(probe::LevelProbe; kwargs...)
    best = first(rank_hierarchies(probe; kwargs...))
    return best.names, Function[probe.levels[i] for i in best.levels]
end

function Base.show(io::IO, ::MIME"text/plain", probe::LevelProbe; top::Int = 5, objective = :worst)
    nq = length(probe.qoi_functions)
    println(io, "LevelProbe: $(length(probe.names)) candidate levels, $(length(probe.params)) samples, $nq QoIs, reference $(probe.names[probe.fine])")
    rows = Matrix{Any}(undef, length(probe.names), 5)
    for i in eachindex(probe.names)
        rows[i, 1] = probe.names[i]
        rows[i, 2] = probe.status[i]
        rows[i, 3] = length(probe.values[i])
        rows[i, 4] = isempty(probe.costs[i]) ? "" : round(mean_cost(probe, i), sigdigits = 3)
        rows[i, 5] = probe.messages[i]
    end
    PrettyTables.pretty_table(io, rows; column_labels = ["Level", "Status", "Samples", "Mean cost", "Note"],
        alignment = :l, fit_table_in_display_horizontally = false, fit_table_in_display_vertically = false)
    ranking = rank_hierarchies(probe; objective)
    isempty(ranking) && return
    rows = Matrix{Any}(undef, min(top, length(ranking)), 4)
    for (r, h) in enumerate(ranking[1:size(rows, 1)])
        rows[r, 1] = join(h.names, " → ")
        rows[r, 2] = round(h.score, sigdigits = 3)
        rows[r, 3] = join(round.(h.speedup, sigdigits = 3), ", ")
        rows[r, 4] = h.samples
    end
    println(io, "Best hierarchies (speed-up over Monte Carlo on the reference level):")
    PrettyTables.pretty_table(io, rows; column_labels = ["Hierarchy", "Score", "Speed-up per QoI", "Samples"],
        alignment = :l, fit_table_in_display_horizontally = false, fit_table_in_display_vertically = false)
end

Base.show(io::IO, probe::LevelProbe) = print(io, "LevelProbe($(length(probe.names)) levels, $(length(probe.params)) samples)")

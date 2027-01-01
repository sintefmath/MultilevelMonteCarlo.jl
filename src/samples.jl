# Per-sample records shared by Monte Carlo, MLMC and the level probe.
#
# A sample is a parameter draw. A level evaluated on a sample leaves a record:
# its QoI values, the value of the variance QoI, its cost and, optionally, its
# output. Because the records are kept per sample and per level name, an
# estimator can reuse the evaluations of another: MC the fine-level samples of
# MLMC, MLMC the samples of MC (after evaluating the level below on them), and
# the level probe the samples of either.

"""
    LevelRecord

Evaluations of one level: for the `k`-th evaluation, the sample index
`samples[k]`, the QoI values `values[k]`, the variance QoI value `vq[k]`, the
cost `costs[k]` and, if the store keeps outputs, the output `outputs[k]`.
"""
mutable struct LevelRecord
    samples::Vector{Int}
    values::Vector{Vector{Float64}}
    vq::Vector{Float64}
    costs::Vector{Float64}
    outputs::Vector{Any}
    index::Dict{Int, Int}
end

LevelRecord() = LevelRecord(Int[], Vector{Float64}[], Float64[], Float64[], Any[], Dict{Int, Int}())

"""
    SampleStore(; keep_params = true, keep_outputs = false)

Record of samples and of the evaluations of levels (by name) on them. Kept by
an [`MLMCResult`](@ref) and a [`LevelProbe`](@ref).

- `params[s]`: the parameters of sample `s` (`nothing` unless `keep_params`).
  They are needed to evaluate another level on a stored sample: to complete
  Monte Carlo samples for MLMC, or to evaluate probe candidates on the samples
  of an earlier run. This requires levels that give the same result for the
  same parameters, e.g. parameters that hold the seed of a random field.
- `records[name]`: the [`LevelRecord`](@ref) of level `name`; outputs are kept
  only if `keep_outputs`.
"""
mutable struct SampleStore
    params::Vector{Any}
    records::Dict{String, LevelRecord}
    keep_params::Bool
    keep_outputs::Bool
end

SampleStore(; keep_params::Bool = true, keep_outputs::Bool = false) =
    SampleStore(Any[], Dict{String, LevelRecord}(), keep_params, keep_outputs)

Base.length(store::SampleStore) = length(store.params)

"""Add a sample with parameters `params`; returns its index."""
function add_sample!(store::SampleStore, params)
    push!(store.params, store.keep_params ? params : nothing)
    return length(store.params)
end

has_evaluation(store::SampleStore, name::AbstractString, s::Integer) =
    haskey(store.records, name) && haskey(store.records[name].index, s)

function sample_params(store::SampleStore, s::Integer)
    store.keep_params || throw(ArgumentError(
        "the samples were stored without parameters (keep_params = false), so other levels cannot be evaluated on them"))
    return store.params[s]
end

"""Record the evaluation of level `name` on sample `s`."""
function record!(store::SampleStore, name::AbstractString, s::Integer, values::AbstractVector{<:Real}, vq::Real,
        cost::Real, output = nothing)
    r = get!(LevelRecord, store.records, name)
    haskey(r.index, s) && throw(ArgumentError("level $name already has an evaluation of sample $s"))
    push!(r.samples, s)
    push!(r.values, collect(Float64, values))
    push!(r.vq, Float64(vq))
    push!(r.costs, Float64(cost))
    store.keep_outputs && push!(r.outputs, output)
    r.index[s] = length(r.samples)
    return store
end

record_position(store::SampleStore, name, s) = store.records[name].index[s]
sample_values(store::SampleStore, name, s) = store.records[name].values[record_position(store, name, s)]
sample_cost(store::SampleStore, name, s) = store.records[name].costs[record_position(store, name, s)]

# Variance QoI of level `name` on sample `s`: `variance_qoi` of the output when
# it is given and the output was kept, otherwise the value recorded at evaluation
function sample_vq(store::SampleStore, name, s, variance_qoi = nothing)
    r = store.records[name]
    k = r.index[s]
    if !isnothing(variance_qoi) && length(r.outputs) >= k
        return Float64(variance_qoi(r.outputs[k]))
    end
    return r.vq[k]
end

"""Total cost of all evaluations in the store."""
store_cost(store::SampleStore) = sum((sum(r.costs; init = 0.0) for r in values(store.records)); init = 0.0)

# Samples level `name` was evaluated on
evaluated_samples(store::SampleStore, name) = haskey(store.records, name) ? store.records[name].samples : Int[]

# Contribution of sample s to MLMC level l of the hierarchy `names`: QoI j, the
# variance QoI and the cost (both levels of a pair). With level weights `w`
# (`w[l][j]`, the variance QoI at index n_qois + 1) the contribution is
# `w[l] Q_l - w[l-1] Q_{l-1}` (see `MLMCResult`); without, `Q_l - Q_{l-1}`.
level_weight(w, l, j) = isnothing(w) ? 1.0 : w[l][j]
correction_value(store, names, l, s, j, w = nothing) = l == 1 ? level_weight(w, 1, j) * sample_values(store, names[1], s)[j] :
    level_weight(w, l, j) * sample_values(store, names[l], s)[j] - level_weight(w, l - 1, j) * sample_values(store, names[l - 1], s)[j]
function correction_vq_value(store, names, l, s, vq, w = nothing)
    k = length(sample_values(store, names[l], s)) + 1
    return l == 1 ? level_weight(w, 1, k) * sample_vq(store, names[1], s, vq) :
           level_weight(w, l, k) * sample_vq(store, names[l], s, vq) - level_weight(w, l - 1, k) * sample_vq(store, names[l - 1], s, vq)
end
pair_cost(store, names, l, s) = sample_cost(store, names[l], s) + (l == 1 ? 0.0 : sample_cost(store, names[l - 1], s))
serves_level(store, names, l, s) = has_evaluation(store, names[l], s) && (l == 1 || has_evaluation(store, names[l - 1], s))

"""
    regression_weights(store, names, samples = all shared samples; variance_qoi = nothing)

Level weights for scaled corrections on the hierarchy `names`, estimated from
the stored `samples` on which all its levels were evaluated: for QoI `j` (and
the variance QoI, last) the weight of level `l` is the regression coefficient
of the top level on it, `w_l = cov(Q_top, Q_l) / var(Q_l)`, and `w_top = 1`.
`w_l Q_l` is then the best linear prediction of `Q_top` from `Q_l`, and the
correction `Q_l - w_{l-1} Q_{l-1}` of a two-level pair has the variance
`(1 - ρ²) var(Q_l)` instead of `var(Q_l - Q_{l-1})`. These are the coefficients of
multifidelity Monte Carlo (Peherstorfer, Willcox and Gunzburger 2016).
"""
function regression_weights(store::SampleStore, names, samples = nothing; variance_qoi = nothing)
    L = length(names)
    S = isnothing(samples) ? [s for s in 1:length(store) if all(n -> has_evaluation(store, n, s), names)] : collect(samples)
    length(S) >= 2 || throw(ArgumentError("need at least 2 samples with all of $names to estimate the weights"))
    nq = length(sample_values(store, names[L], S[1]))
    val(l, s, j) = j <= nq ? sample_values(store, names[l], s)[j] : sample_vq(store, names[l], s, variance_qoi)
    w = [ones(nq + 1) for _ in 1:L]
    for j in 1:(nq + 1)
        top = [val(L, s, j) for s in S]
        for l in 1:(L - 1)
            q = [val(l, s, j) for s in S]
            v = sample_var(q)
            w[l][j] = v > 0 ? sample_cov(q, top) / v : 0.0
        end
    end
    return w
end

sample_cov(x, y) = length(x) < 2 ? 0.0 : (mx = sum(x) / length(x); my = sum(y) / length(y);
    sum((x .- mx) .* (y .- my)) / (length(x) - 1))

"""
    assign_samples(store, names; split = :equal, variance_qoi = nothing, exclude = (), weights = nothing)
        -> (level_samples, completable)

Assign the stored samples to the levels of the hierarchy `names` (coarsest
first). Sample `s` can serve level `l` if level `names[l]` and, for `l > 1`,
`names[l - 1]` were evaluated on it. Each sample serves at most one level, so
that the levels are estimated from independent samples. Samples that can serve
one level go there; samples that can serve several (as those of a level probe)
are shared out: in equal numbers with `split = :equal`, in proportion to the
optimal MLMC allocation `√(V_l / C_l)` of the variance QoI with
`split = :optimal` (at least 2 per level).

`completable` lists `(s, l)` for the samples that serve no level but have an
evaluation of `names[l]` (`l > 1`, the highest such): evaluating `names[l - 1]`
on them would make them samples of level `l`, e.g. Monte Carlo samples of the
fine level. Samples in `exclude` are left out.
"""
function assign_samples(store::SampleStore, names; split::Symbol = :equal, variance_qoi = nothing, exclude = (),
        weights = nothing)
    L = length(names)
    level_samples = [Int[] for _ in 1:L]
    multi = Tuple{Int, Vector{Int}}[]
    completable = Tuple{Int, Int}[]
    excluded = Set{Int}(exclude)
    for s in 1:length(store)
        s in excluded && continue
        opts = [l for l in 1:L if serves_level(store, names, l, s)]
        if length(opts) == 1
            push!(level_samples[opts[1]], s)
        elseif length(opts) > 1
            push!(multi, (s, opts))
        else
            l = findlast(l -> l > 1 && has_evaluation(store, names[l], s), 1:L)
            isnothing(l) || push!(completable, (s, l))
        end
    end
    isempty(multi) && return level_samples, completable
    m = length(multi)
    levels = sort(unique(reduce(vcat, last.(multi))))
    target = zeros(L)
    if split === :equal
        target[levels] .= m / length(levels)
    elseif split === :optimal
        V = zeros(L)
        C = zeros(L)
        for l in levels
            ss = [s for (s, o) in multi if l in o]
            V[l] = sample_var([correction_vq_value(store, names, l, s, variance_qoi, weights) for s in ss])
            C[l] = sum(pair_cost(store, names, l, s) for s in ss) / length(ss)
        end
        w = zeros(L)
        w[levels] = sqrt.(max.(V[levels], eps()) ./ C[levels])
        minimum_each = min(2, m ÷ length(levels))
        target[levels] .= minimum_each .+ w[levels] ./ sum(w[levels]) .* (m - minimum_each * length(levels))
    else
        throw(ArgumentError("split must be :equal or :optimal"))
    end
    taken = zeros(Int, L)
    for (s, opts) in multi
        l = opts[argmax([target[l] - taken[l] for l in opts])]
        taken[l] += 1
        push!(level_samples[l], s)
    end
    foreach(sort!, level_samples)
    return level_samples, completable
end

sample_var(x) = length(x) < 2 ? 0.0 : (m = sum(x) / length(x); sum(abs2, x .- m) / (length(x) - 1))

"""
    nested_samples(store, names; exclude = ()) -> (level_samples, completable)

Nested sample sets for the hierarchy `names` (coarsest first): level `l` gets
every stored sample on which the levels `names[1:l]` were all evaluated, so
the samples of level `l + 1` are also samples of level `l`. Each sample thus
serves every level it was evaluated on: a sample evaluated on the whole
hierarchy enters the coarsest level, every correction and the top level.

`completable` lists `(s, h)` for the samples that have an evaluation of
`names[h]` (the highest) but miss one of the levels below it: evaluating the
missing levels on them would make them samples of levels `1:h`, e.g. the
samples of Monte Carlo on the fine level. Samples in `exclude` are left out.
"""
function nested_samples(store::SampleStore, names; exclude = ())
    L = length(names)
    level_samples = [Int[] for _ in 1:L]
    completable = Tuple{Int, Int}[]
    excluded = Set{Int}(exclude)
    for s in 1:length(store)
        s in excluded && continue
        h = findlast(l -> has_evaluation(store, names[l], s), 1:L)
        isnothing(h) && continue
        top = something(findfirst(l -> !has_evaluation(store, names[l], s), 1:L), L + 1) - 1
        for l in 1:top
            push!(level_samples[l], s)
        end
        top < h && push!(completable, (s, h))
    end
    return level_samples, completable
end

# Variance coefficients of the estimator with nested samples, for QoI j (the
# variance QoI at n_qois + 1): with N_l = |S_l| and S_m ⊆ S_l for m > l,
#   Var = Σ_l Var(Δ_l)/N_l + 2 Σ_{l<m} Cov(Δ_l, Δ_m)/N_l = Σ_l D_l / N_l,
#   D_l = Var(Δ_l) + 2 Σ_{m>l} Cov(Δ_l, Δ_m),
# where Δ_l is the contribution of level l (see `correction_value`). Var(Δ_l) is
# estimated on S_l and Cov(Δ_l, Δ_m) on S_m. With the regression weights of two
# levels the covariance vanishes, and D_l are the MLMC variances.
function nested_coefficients(store, names, level_samples, j, n_qois; variance_qoi = nothing, weights = nothing)
    L = length(names)
    Δ(l, s) = j <= n_qois ? correction_value(store, names, l, s, j, weights) :
              correction_vq_value(store, names, l, s, variance_qoi, weights)
    D = zeros(L)
    for l in 1:L
        D[l] = sample_var([Δ(l, s) for s in level_samples[l]])
        for m in (l + 1):L
            S = level_samples[m]
            D[l] += 2 * sample_cov([Δ(l, s) for s in S], [Δ(m, s) for s in S])
        end
    end
    return D
end

nested_variance(D, N) = sum(N[l] > 0 ? D[l] / N[l] : 0.0 for l in eachindex(D))

# Sample counts with nested samples, up to a common factor: N_l ∝ √(D_l / c_l)
# with c_l the cost of level l alone (each sample of S_l pays it once), made
# non-increasing towards the top (S_{l+1} ⊆ S_l). Coefficients D_l ≤ 0 (a level
# that does not help) get no samples beyond those of the level above.
function nested_allocation(D, c)
    a = sqrt.(max.(D, 0.0) ./ max.(c, eps()))
    for l in (length(a) - 1):-1:1
        a[l] = max(a[l], a[l + 1])
    end
    return a
end

# Work (cost × variance) of the nested estimator per unit squared tolerance, for
# the allocation `nested_allocation`: N = t a gives variance Σ D_l/(t a_l) and
# cost t Σ a_l c_l, so for variance ε² the cost is (Σ a_l c_l)(Σ D_l / a_l) / ε².
# Equal to the MLMC work (Σ_l √(D_l c_l))² when the allocation needs no fix.
function nested_work(D, c)
    a = nested_allocation(D, c)
    all(iszero, a) && return 0.0
    return sum(a .* c) * max(sum(a[l] > 0 ? max(D[l], 0.0) / a[l] : 0.0 for l in eachindex(a)), 0.0)
end

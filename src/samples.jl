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

_position(store::SampleStore, name, s) = store.records[name].index[s]
sample_values(store::SampleStore, name, s) = store.records[name].values[_position(store, name, s)]
sample_cost(store::SampleStore, name, s) = store.records[name].costs[_position(store, name, s)]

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
# variance QoI and the cost (both levels of a pair)
_contribution(store, names, l, s, j) = l == 1 ? sample_values(store, names[1], s)[j] :
    sample_values(store, names[l], s)[j] - sample_values(store, names[l - 1], s)[j]
_vq_contribution(store, names, l, s, vq) = l == 1 ? sample_vq(store, names[1], s, vq) :
    sample_vq(store, names[l], s, vq) - sample_vq(store, names[l - 1], s, vq)
_pair_cost(store, names, l, s) = sample_cost(store, names[l], s) + (l == 1 ? 0.0 : sample_cost(store, names[l - 1], s))
_serves(store, names, l, s) = has_evaluation(store, names[l], s) && (l == 1 || has_evaluation(store, names[l - 1], s))

"""
    assign_samples(store, names; split = :equal, variance_qoi = nothing, exclude = ())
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
function assign_samples(store::SampleStore, names; split::Symbol = :equal, variance_qoi = nothing, exclude = ())
    L = length(names)
    level_samples = [Int[] for _ in 1:L]
    multi = Tuple{Int, Vector{Int}}[]
    completable = Tuple{Int, Int}[]
    excluded = Set{Int}(exclude)
    for s in 1:length(store)
        s in excluded && continue
        opts = [l for l in 1:L if _serves(store, names, l, s)]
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
            V[l] = _var([_vq_contribution(store, names, l, s, variance_qoi) for s in ss])
            C[l] = sum(_pair_cost(store, names, l, s) for s in ss) / length(ss)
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

_var(x) = length(x) < 2 ? 0.0 : (m = sum(x) / length(x); sum(abs2, x .- m) / (length(x) - 1))

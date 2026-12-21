using Test, Random
using MultilevelMonteCarlo
import MultilevelMonteCarlo: sample_values, evaluated_samples

# QoI values of probe candidate `name` on its i-th probe sample
pv(probe, name, i) = sample_values(probe.store, name, probe.samples[i])
nevals(probe, name) = length(evaluated_samples(probe.store, name))

# Model with level width h: the correction Q_h - Q_{h/2} has variance ∝ h² and the
# cost is h⁻². The levels return (output, cost) so that the costs are exact.
model(p, h) = sin(p[1]) + p[2] + h * (cos(p[1]) + 0.3p[2]^2)
level_h(h) = setup -> (p -> ([model(p, h), 2model(p, h)^2], h^-2))

@testset "Level selection" begin
    rng = MersenneTwister(1)
    draw() = randn(rng, 2)
    constructors = [
        "h=1/2" => level_h(1 / 2),
        "h=1/4" => level_h(1 / 4),
        "h=1/8" => level_h(1 / 8),
        # As dear as h=1/2 but uncorrelated with the others: should be discarded
        "noise" => setup -> (p -> ([10randn(rng), 10randn(rng)], 4.0)),
        "unavailable" => setup -> nothing,
        "broken" => setup -> error("cannot build"),
        "fails" => setup -> (p -> error("diverged")),
        "fine" => level_h(1 / 16),
    ]
    qois = Function[out -> out[1], out -> out[2]]
    probe = probe_levels(nothing, constructors, qois, draw; initial_samples = 16, max_samples = 64, info_level = 0)
    st = Dict(zip(probe.names, probe.status))
    @test st["unavailable"] == :infeasible
    @test st["broken"] == :infeasible
    @test st["fails"] == :infeasible
    @test st["noise"] == :discarded
    @test st["fine"] == :active

    names, levels = best_hierarchy(probe)
    @test names[end] == "fine"
    @test !("noise" in names)
    @test length(names) >= 2
    @test all(l -> l isa Function, levels)

    # Plain Monte Carlo on the reference level has speed-up 1
    mc = hierarchy_statistics(probe, ["fine"])
    @test all(mc.speedup .≈ 1)
    best = first(rank_hierarchies(probe))
    @test best.score > 2
    @test best.score ≈ minimum(best.speedup)
    # The reference level is appended when it is left out
    # A hierarchy that ends below the reference level is truncated: it needs a tolerance
    @test hierarchy_statistics(probe, ["h=1/2"]).names == ["h=1/2"]
    @test all(isnan, hierarchy_statistics(probe, ["h=1/2"]).speedup)
    @test_throws ArgumentError hierarchy_statistics(probe, ["fine", "h=1/2"])
    # Hand-made adjustments: reordering the suggestion makes it worse
    rev = hierarchy_statistics(probe, vcat(reverse(names[1:end-1]), "fine"))
    @test length(names) == 2 || rev.score < best.score
    @test_throws ArgumentError hierarchy_statistics(probe, ["broken"])
    # Trying every ordering finds at least as good a hierarchy
    @test first(rank_hierarchies(probe; ordering = :any)).score >= best.score - 1e-12
    # The mean objective is at least the worst
    @test first(rank_hierarchies(probe; objective = :mean)).score >= best.score - 1e-12

    # Reactivating a discarded level evaluates it on the samples it missed
    activate_levels!(probe, ["noise"])
    probe_levels!(probe, draw; batch = 4, max_samples = length(probe.samples) + 4, info_level = 0)
    @test nevals(probe, "noise") == length(probe.samples)
    @test probe.status[findfirst(==("noise"), probe.names)] == :discarded

    # A NamedTuple of constructors works too, and the fine level can be named
    p2 = probe_levels(nothing, (coarse = level_h(1 / 2), fine = level_h(1 / 8), extra = level_h(1 / 4)),
        qois, draw; fine = :fine, max_samples = 8, info_level = 0)
    @test p2.names[p2.fine] == "fine"
    @test_throws ArgumentError probe_levels(nothing, ["a" => level_h(1)], qois, draw; fine = :b)

    # A candidate as dear as the reference is discarded after two samples, within the first batch
    calls = Ref(0)
    dear = setup -> (p -> (calls[] += 1; ([model(p, 1 / 16), 2model(p, 1 / 16)^2], 1.5 * 16^2)))
    p3 = probe_levels(nothing, ["h=1/2" => level_h(1 / 2), "dear" => dear, "fine" => level_h(1 / 16)],
        qois, draw; initial_samples = 8, max_samples = 8, info_level = 0)
    @test p3.status[2] == :discarded
    @test calls[] == 2
    @test occursin("1.5", p3.messages[2])
    p4 = probe_levels(nothing, ["h=1/2" => level_h(1 / 2), "dear" => dear, "fine" => level_h(1 / 16)],
        qois, draw; initial_samples = 8, max_samples = 8, max_cost_ratio = Inf, info_level = 0)
    @test p4.status[2] == :active

    # The probe stops once the best hierarchy of the previous batch still scores within stop_factor of the best
    # (max_levels = 2 so that it does not stop because every level is in the best hierarchy)
    lv = ["h=1/2" => level_h(1 / 2), "h=1/4" => level_h(1 / 4), "h=1/8" => level_h(1 / 8), "fine" => level_h(1 / 16)]
    p5 = probe_levels(nothing, lv, qois, draw; initial_samples = 16, batch_size = 8, max_samples = 400,
        prune_factor = Inf, max_levels = 2, info_level = 0)
    @test 24 <= length(p5.samples) < 400
    p6 = probe_levels(nothing, lv, qois, draw; initial_samples = 16, batch_size = 8, max_samples = 64,
        prune_factor = Inf, max_levels = 2, stable_batches = nothing, info_level = 0)
    @test length(p6.samples) == 64
    @test_throws ArgumentError probe_levels(nothing, lv, qois, draw; stable_batches = 0, info_level = 0)
    @test_throws ArgumentError probe_levels(nothing, lv, qois, draw; stop_factor = 0.9, info_level = 0)
    # The stopping rule compares scores: with an unbounded stop_factor any previous best is good enough,
    # so the probe stops after the second batch; with stop_factor = 1 it needs a best that is not beaten
    p7 = probe_levels(nothing, lv, qois, draw; initial_samples = 16, batch_size = 8, max_samples = 400,
        prune_factor = Inf, max_levels = 2, stop_factor = Inf, info_level = 0)
    @test length(p7.samples) == 24
    p8 = probe_levels(nothing, lv, qois, draw; initial_samples = 16, batch_size = 8, max_samples = 400,
        prune_factor = Inf, max_levels = 2, stop_factor = 1, info_level = 0)
    @test 24 <= length(p8.samples) < 400
end

@testset "Probe caching and MLMC warm start" begin
    rng = MersenneTwister(2)
    draw() = randn(rng, 2)
    calls = Dict{String, Int}()
    counted(name, h) = setup -> (p -> (calls[name] = get(calls, name, 0) + 1; ([model(p, h), 2model(p, h)^2], h^-2)))
    constructors = ["h=1/2" => counted("h=1/2", 1 / 2), "h=1/4" => counted("h=1/4", 1 / 4),
        "fine" => counted("fine", 1 / 8)]
    qois = Function[out -> out[1], out -> out[2]]
    path = joinpath(mktempdir(), "probe.jls")
    probe = probe_levels(nothing, constructors, qois, draw; initial_samples = 12, max_samples = 12,
        cache = path, info_level = 0)
    @test isfile(path)
    @test length(probe.store.records["h=1/2"].outputs) == 12

    # Loading without constructors gives the data only
    data = load_probe(path)
    @test all(pv(data, "fine", i) == pv(probe, "fine", i) for i in 1:12)
    @test hierarchy_statistics(data, ["h=1/2", "fine"]).score ≈ hierarchy_statistics(probe, ["h=1/2", "fine"]).score
    @test_throws ArgumentError hierarchy_levels(data, ["h=1/2"])
    # The cache is continued, not restarted
    probe2 = probe_levels(nothing, constructors, qois, draw; initial_samples = 6, max_samples = 18,
        cache = path, info_level = 0, prune_factor = Inf)
    @test length(probe2.samples) == 18
    @test all(pv(probe2, "fine", i) == pv(probe, "fine", i) for i in 1:12)
    @test_throws ArgumentError probe_levels(nothing, ["other" => counted("x", 1)], qois, draw; cache = path, info_level = 0)

    # Equal split: every sample is used by exactly one level
    names = ["h=1/2", "h=1/4", "fine"]
    warm = mlmc_result(probe2, names)
    @test warm.names == ["h=1/2", "h=1/4", "fine"]
    @test [a[1].n for a in warm.accs] == [6, 6, 6]
    lnames = ["h=1/2", "h=1/4", "fine"]
    q(i, s, j) = pv(probe2, lnames[i], s)[j]
    @test warm.accs[2][1].mean ≈ sum(q(2, s, 1) - q(1, s, 1) for s in 2:3:18) / 6
    @test warm.accs[1][3].mean ≈ sum(sum(abs2, pv(probe2, "h=1/2", s)) for s in 1:3:18) / 6
    @test [c.mean for c in warm.cost_accs] ≈ [4, 4 + 16, 16 + 64]
    @test all(c -> c.n == 18, warm.cost_accs)
    @test level_costs(warm) ≈ [4, 4 + 16, 16 + 64]
    # The result of the probe has the estimates of its samples, and costs the whole probe
    @test warm.samples == [6, 6, 6]
    @test warm.estimates[1] ≈ sum(warm.accs[l][1].mean for l in 1:3)
    @test all(warm.rmse .> 0)
    @test probe_cost(probe2) ≈ 18 * (4 + 16 + 64)
    @test warm.cost ≈ probe_cost(probe2)
    @test warm.warm_start_cost == 0 && warm.iterations == 0
    # Optimal split puts more samples on the cheap level
    wopt = mlmc_result(probe2, names; split = :optimal)
    @test sum(a[1].n for a in wopt.accs) == 18
    @test wopt.accs[1][1].n > wopt.accs[3][1].n >= 2
    # variance_qoi on the outputs
    wv = mlmc_result(probe2, names; variance_qoi = out -> out[1])
    @test wv.accs[1][3].mean ≈ wv.accs[1][1].mean
    @test_throws ArgumentError mlmc_result(probe2, ["h=1/2", "h=1/4", "fine", "fine"])

    # Adaptive MLMC from the warm start: no warm-up evaluations
    levels = hierarchy_levels(probe2, names)
    before = copy(calls)
    # (allocation on the first QoI, as for wv, to keep the sample counts small)
    res = mlmc_estimate_adaptive(levels, qois, draw; warm_start = wv, variance_qoi = out -> out[1],
        tolerance = 0.05, info_level = 0, iteration_cost_limit = 1000)
    @test res isa MLMCResult
    @test res.names == wv.names
    @test all(res.samples .>= 6)
    @test isapprox(res.estimates[1], sum(pv(probe2, "fine", s)[1] for s in 1:18) / 18; atol = 0.5)
    @test res.converged && res.tolerance == 0.05
    @test res.rmse[1] <= 0.05 * 1.05
    # Cost: the probe as warm start, plus the new samples at their exact costs
    @test res.warm_start_cost ≈ wv.cost
    added = sum((res.samples[l] - wv.samples[l]) * [4, 20, 80][l] for l in 1:3)
    @test new_cost(res) ≈ added
    @test res.cost ≈ wv.cost + added
    # The result continues: a tighter tolerance adds samples on top
    before_more = copy(calls)
    res2 = mlmc_estimate_adaptive(levels, qois, draw; warm_start = res, variance_qoi = out -> out[1],
        tolerance = 0.02, info_level = 0, iteration_cost_limit = 1000)
    @test all(res2.samples .>= res.samples)
    @test sum(res2.samples) > sum(res.samples)
    @test res2.warm_start_cost ≈ res.cost
    @test new_cost(res2) ≈ sum((res2.samples[l] - res.samples[l]) * [4, 20, 80][l] for l in 1:3)
    @test calls["fine"] - before_more["fine"] == res2.samples[3] - res.samples[3]
    # Without a warm start the names default and the warm start cost is zero
    cold = mlmc_estimate_adaptive(levels, qois, draw; initial_samples = 3, tolerance = 10.0, info_level = 0,
        cost_per_level = [4.0, 20.0, 80.0])
    @test cold.names == ["level 1", "level 2", "level 3"]
    @test cold.warm_start_cost == 0
    @test cold.cost ≈ sum(cold.samples .* [4, 20, 80])
    @test cold.cost_accs[2].mean ≈ 20
    @test occursin("warm start", sprint(show, MIME"text/plain"(), res2))
    # min_samples tops the warm-started levels up before the first allocation
    calls_min = copy(calls)
    r9 = mlmc_estimate_adaptive(levels, qois, draw; warm_start = warm, min_samples = 9, tolerance = 1e6,
        info_level = 0)
    @test r9.samples == [9, 9, 9]
    @test calls["fine"] - calls_min["fine"] == 3
    @test calls["h=1/2"] - calls_min["h=1/2"] == 3 + 3
    @test_throws AssertionError mlmc_estimate_adaptive(levels, qois, draw; warm_start = warm, min_samples = 1, info_level = 0)
    # Without warm start the warm-up evaluates every level initial_samples times
    calls_cold = copy(calls)
    mlmc_estimate_adaptive(levels, qois, draw; initial_samples = 3, tolerance = 10.0, info_level = 0)
    @test calls["h=1/2"] - calls_cold["h=1/2"] >= 3 + 3
    # A warm start for the wrong number of levels is refused
    @test_throws AssertionError mlmc_estimate_adaptive(levels[2:3], qois, draw; warm_start = warm, info_level = 0)
end

@testset "Reuse of samples across Monte Carlo, MLMC and the probe" begin
    rng = MersenneTwister(4)
    # The parameters are a seed: a level gives the same result for the same parameters
    draw() = (seed = rand(rng, UInt64),)
    x(p) = randn(MersenneTwister(p.seed), 2)
    calls = Dict{String, Int}()
    lev(name, h) = p -> (calls[name] = get(calls, name, 0) + 1; ([model(x(p), h), 2model(x(p), h)^2], h^-2))
    qois = Function[out -> out[1], out -> out[2]]
    vq = out -> out[1]
    c, m, f = lev("c", 1 / 2), lev("m", 1 / 4), lev("f", 1 / 8)
    kw = (variance_qoi = vq, info_level = 0, iteration_cost_limit = 1000)

    # Adaptive Monte Carlo
    mc = mc_estimate_adaptive(f, qois, draw; level_name = "f", tolerance = 0.1, initial_samples = 10, kw...)
    @test mc.names == ["f"]
    @test mc.converged && mc.rmse[1] <= 0.1 * 1.05
    @test mc.cost ≈ 64 * mc.samples[1]
    @test length(mc.store) == mc.samples[1]
    # Continued with a tighter tolerance it keeps its samples
    n_f = calls["f"]
    mc2 = mc_estimate_adaptive(f, qois, draw; warm_start = mc, tolerance = 0.07, kw...)
    @test calls["f"] - n_f == mc2.samples[1] - mc.samples[1]
    @test mc2.warm_start_cost ≈ mc.cost

    # MLMC from the Monte Carlo result: its fine samples get the middle level
    # evaluated on them and become samples of the top correction
    n_m = get(calls, "m", 0)
    ml = mlmc_estimate_adaptive([c, m, f], qois, draw; level_names = ["c", "m", "f"], warm_start = mc2,
        tolerance = 0.07, kw...)
    @test ml.samples[3] >= mc2.samples[1]
    @test calls["m"] - n_m >= mc2.samples[1]
    @test ml.warm_start_cost ≈ mc2.cost
    reused = mc2.samples[1]
    @test new_cost(ml) ≈ 16 * reused + 4 * ml.samples[1] + 20 * ml.samples[2] + 80 * (ml.samples[3] - reused)
    @test ml.cost ≈ mc2.cost + new_cost(ml)
    @test isapprox(ml.estimates[1], mc2.estimates[1]; atol = 0.3)

    # Monte Carlo on the fine level from the MLMC result reuses every fine evaluation
    n_f = calls["f"]
    mc3 = mc_estimate_adaptive(f, qois, draw; warm_start = ml, tolerance = 1.0, kw...)
    @test mc3.names == ["f"]
    @test mc3.samples[1] == ml.samples[3]
    @test calls["f"] == n_f
    @test new_cost(mc3) == 0

    # The probe from the MLMC result: its fine samples are the probe samples, and
    # only the candidates missing on them are evaluated
    cons = ["c" => _ -> c, "m" => _ -> m, "f" => _ -> f]
    n_c, n_f = calls["c"], calls["f"]
    probe = probe_levels(nothing, cons, qois, draw; warm_start = ml, max_samples = 0, info_level = 0)
    @test length(probe.samples) == ml.samples[3]
    @test calls["f"] == n_f
    @test calls["c"] - n_c == ml.samples[3]
    @test probe.start_cost ≈ ml.cost
    @test probe_cost(probe) ≈ ml.cost + 4 * ml.samples[3]
    # ... and from the Monte Carlo result
    pm = probe_levels(nothing, cons, qois, draw; warm_start = mc, max_samples = 0, info_level = 0)
    @test length(pm.samples) == mc.samples[1]
    @test first(rank_hierarchies(pm)).score > 1

    # keep_samples = false keeps only the accumulators: it continues on the same level only
    bare = mc_estimate_adaptive(f, qois, draw; level_name = "f", tolerance = 0.2, initial_samples = 10,
        keep_samples = false, kw...)
    @test isnothing(bare.store)
    more = mc_estimate_adaptive(f, qois, draw; warm_start = bare, tolerance = 0.1, kw...)
    @test more.samples[1] >= bare.samples[1] && isnothing(more.store)
    @test_throws ArgumentError mlmc_estimate_adaptive([c, f], qois, draw; level_names = ["c", "f"], warm_start = bare, kw...)
    @test_throws ArgumentError probe_levels(nothing, cons, qois, draw; warm_start = bare, info_level = 0)
    # keep_params = false: samples are reused as they are, but cannot be completed
    nop = mc_estimate_adaptive(f, qois, draw; level_name = "f", tolerance = 0.2, initial_samples = 10,
        keep_params = false, kw...)
    @test mc_estimate_adaptive(f, qois, draw; warm_start = nop, tolerance = 0.2, kw...).samples[1] >= nop.samples[1]
    @test_throws ArgumentError mlmc_estimate_adaptive([c, f], qois, draw; level_names = ["c", "f"], warm_start = nop, kw...)
end

@testset "Plain Monte Carlo on a coarse level" begin
    rng = MersenneTwister(5)
    draw() = randn(rng, 2)
    # A cheap level with a small bias against the reference level
    near = setup -> (p -> ([model(p, 0.002)], 1.0))
    ref = setup -> (p -> ([model(p, 0.0)], 100.0))
    qois = Function[out -> out[1]]
    probe = probe_levels(nothing, ["near" => near, "fine" => ref], qois, draw; initial_samples = 16,
        max_samples = 16, info_level = 0)
    # Without a tolerance only hierarchies that end at the reference level are ranked
    @test all(h -> h.top == probe.fine, rank_hierarchies(probe))
    # With a loose tolerance plain Monte Carlo on the cheap level wins
    best = first(rank_hierarchies(probe; tolerance = 0.1))
    @test best.names == ["near"]
    @test best.bias_bound[1] < 0.1
    @test best.speedup[1] > 50
    names, levels = best_hierarchy(probe; tolerance = 0.1)
    @test names == ["near"] && length(levels) == 1
    # With a tolerance below the bias it is useless, and the hierarchy ends at the reference level
    st = hierarchy_statistics(probe, ["near"]; tolerance = 1e-4)
    @test st.speedup[1] == 0
    @test first(rank_hierarchies(probe; tolerance = 1e-4)).top == probe.fine
    # The probe result for a coarse level is Monte Carlo on it, for mc_estimate_adaptive
    start = mlmc_result(probe, ["near"])
    @test start.names == ["near"] && start.samples == [16]
    res = mc_estimate_adaptive(levels[1], qois, draw; warm_start = start, tolerance = 0.1, info_level = 0)
    @test res.names == ["near"] && res.rmse[1] <= 0.105
end

@testset "Relative tolerance" begin
    rng = MersenneTwister(5)
    draw() = randn(rng, 2)
    # QoIs with a mean of about 3, the second in a unit 1000 times smaller
    near = setup -> (p -> ([3 + model(p, 0.002), 1000 * (3 + model(p, 0.002))], 1.0))
    ref = setup -> (p -> ([3 + model(p, 0.0), 1000 * (3 + model(p, 0.0))], 100.0))
    qois = Function[out -> out[1], out -> out[2]]
    probe = probe_levels(nothing, ["near" => near, "fine" => ref], qois, draw; initial_samples = 16,
        max_samples = 16, info_level = 0)
    m = [sum(pv(probe, "fine", i)[j] for i in 1:16) / 16 for j in 1:2]
    # A relative tolerance is that fraction of the mean on the reference level, per QoI
    st = hierarchy_statistics(probe, ["near"]; relative_tolerance = [0.05, 0.01])
    @test st.tolerance ≈ [0.05, 0.01] .* abs.(m)
    ab = hierarchy_statistics(probe, ["near"]; tolerance = st.tolerance)
    @test st.work ≈ ab.work && st.speedup ≈ ab.speedup
    # A QoI scaled by 1000 has the same relative tolerance and speed-up
    st2 = hierarchy_statistics(probe, ["near"]; relative_tolerance = 0.05)
    @test st2.speedup[1] ≈ st2.speedup[2]
    # Truncated hierarchies are ranked with it, as with an absolute tolerance
    @test any(h -> h.top != probe.fine, rank_hierarchies(probe; relative_tolerance = 0.05))
    @test_throws ArgumentError hierarchy_statistics(probe, ["near"]; tolerance = 0.1, relative_tolerance = 0.01)
    @test_throws ArgumentError hierarchy_statistics(probe, ["near"]; relative_tolerance = [0.1, 0.1, 0.1])
    # The probe keeps it among its ranking settings
    probe_levels!(probe, draw; max_samples = 16, relative_tolerance = 0.05, info_level = 0)
    @test probe.ranking.relative_tolerance == 0.05
    @test occursin("relative tolerance 0.05", sprint(show, MIME("text/plain"), probe))
end

@testset "Scaled corrections" begin
    rng = MersenneTwister(6)
    draw() = randn(rng, 2)
    # The coarse level reacts twice as strongly as the reference level: strongly
    # correlated, but Q_f - Q_c varies as much as Q_f. E[Q_f] = 0.
    qf(p) = sin(p[1]) + p[2]
    coarse = setup -> (p -> ([2qf(p) + 0.1p[1]^2], 1.0))
    fine = setup -> (p -> ([qf(p)], 100.0))
    qois = Function[out -> out[1]]
    probe = probe_levels(nothing, ["c" => coarse, "fine" => fine], qois, draw; initial_samples = 32,
        max_samples = 32, prune_factor = Inf, info_level = 0)
    plain = hierarchy_statistics(probe, ["c", "fine"])
    scaled = hierarchy_statistics(probe, ["c", "fine"]; scaled = true)
    @test plain.speedup[1] < 1
    @test scaled.speedup[1] > 5
    @test isapprox(scaled.weights[1, 1], 0.5; atol = 0.05)
    @test scaled.weights[2, 1] == 1
    @test scaled.variances[2, 1] < 0.1 * plain.variances[2, 1]
    # Without scaling plain Monte Carlo wins, with scaling the two-level hierarchy
    @test first(rank_hierarchies(probe)).names == ["fine"]
    @test first(rank_hierarchies(probe; scaled = true)).names == ["c", "fine"]

    # Weights by regression on stored samples
    w = regression_weights(probe.store, ["c", "fine"])
    @test w[1][1] ≈ scaled.weights[1, 1]
    @test w[2] == [1.0, 1.0]

    # The probe result with scaled corrections, and an MLMC run from it, which keeps the weights
    start = mlmc_result(probe, ["c", "fine"]; scaled = true)
    @test start.weights[1][1] ≈ scaled.weights[1, 1]
    levels = hierarchy_levels(probe, ["c", "fine"])
    res = mlmc_estimate_adaptive(levels, qois, draw; warm_start = start, tolerance = 0.05, info_level = 0,
        iteration_cost_limit = 1000)
    @test res.weights == start.weights
    @test res.converged
    @test abs(res.estimates[1]) < 4 * res.rmse[1] + 0.02
    @test level_variances(res)[2] < 0.1 * hierarchy_statistics(probe, ["fine"]).variances[1, 1]
    # Its cost beats plain Monte Carlo on the reference level to the same RMSE
    mc_cost = hierarchy_statistics(probe, ["fine"]).variances[1, 1] / res.rmse[1]^2 * 100
    @test new_cost(res) < mc_cost / 3
    # Continuing it with other weights is refused; other levels start from given weights
    @test_throws ArgumentError mlmc_estimate_adaptive(levels, qois, draw; warm_start = res,
        weights = [ones(2), ones(2)], info_level = 0)
    mc = mc_estimate_adaptive(levels[2], qois, draw; warm_start = res, tolerance = 1.0, info_level = 0)
    @test mc.weights == [[1.0, 1.0]]
    # MC reuses every fine evaluation: the MLMC's corrections and all probe samples
    @test mc.samples[1] == nevals(probe, "fine") + (res.samples[2] - start.samples[2])
    @test mc.samples[1] > res.samples[2]
end

@testset "Nested samples" begin
    # Sample sets: every sample enters each level up to the first one it lacks
    store = SampleStore()
    for s in 1:3
        MultilevelMonteCarlo.add_sample!(store, (seed = s,))
    end
    MultilevelMonteCarlo.record!(store, "c", 1, [1.0], 1.0, 1.0)
    MultilevelMonteCarlo.record!(store, "f", 1, [2.0], 4.0, 10.0)
    MultilevelMonteCarlo.record!(store, "c", 2, [1.5], 2.25, 1.0)
    MultilevelMonteCarlo.record!(store, "f", 3, [3.0], 9.0, 10.0)
    level_samples, completable = nested_samples(store, ["c", "f"])
    @test level_samples == [[1, 2], [1]]
    @test completable == [(3, 2)]

    rng = MersenneTwister(7)
    draw() = randn(rng, 2)
    qf(p) = sin(p[1]) + p[2]
    coarse = setup -> (p -> ([2qf(p) + 0.1p[1]^2], 1.0))
    fine = setup -> (p -> ([qf(p)], 100.0))
    qois = Function[out -> out[1]]
    probe = probe_levels(nothing, ["c" => coarse, "fine" => fine], qois, draw; initial_samples = 32,
        max_samples = 32, prune_factor = Inf, info_level = 0)

    # On the probe samples alone (every sample on both levels) the nested
    # estimator is plain Monte Carlo on the reference level: nothing is lost
    start = mlmc_result(probe, ["c", "fine"]; scaled = true, nested = true)
    mc = mlmc_result(probe, ["fine"])
    @test start.nested
    @test start.samples == [32, 32]
    @test start.estimates[1] ≈ mc.estimates[1]
    @test start.rmse[1] ≈ mc.rmse[1]
    # whereas splitting the samples among the levels loses precision
    @test mlmc_result(probe, ["c", "fine"]; scaled = true).rmse[1] > start.rmse[1]

    # Probe statistics: with scaled corrections nested samples need less work,
    # since the coarse evaluation of a correction also serves the coarsest level
    split_stats = hierarchy_statistics(probe, ["c", "fine"]; scaled = true)
    nested_stats = hierarchy_statistics(probe, ["c", "fine"]; scaled = true, nested = true)
    @test nested_stats.costs ≈ [1.0, 100.0]
    @test nested_stats.speedup[1] > split_stats.speedup[1]
    @test first(rank_hierarchies(probe; scaled = true, nested = true)).names == ["c", "fine"]

    # The printed probe ranks with the probe's own settings
    @test occursin("unscaled, independent levels", sprint(show, MIME"text/plain"(), probe))
    path = joinpath(mktempdir(), "probe.jls")
    pn = probe_levels(nothing, ["c" => coarse, "fine" => fine], qois, draw; initial_samples = 8, max_samples = 8,
        scaled = true, nested = true, objective = s -> s[1], cache = path, info_level = 0)
    @test pn.ranking.scaled && pn.ranking.nested
    shown = sprint(show, MIME"text/plain"(), pn)
    @test occursin("objective custom, scaled, nested", shown)
    best = first(rank_hierarchies(pn; scaled = true, nested = true))
    @test occursin(string(round(best.score, sigdigits = 3)), shown)
    @test occursin("unscaled", sprint(io -> show(io, MIME"text/plain"(), pn; scaled = false)))
    # A function objective is not saved, the other settings are
    loaded = load_probe(path)
    @test loaded.ranking.nested && !haskey(loaded.ranking, :objective)
    # D_1 + D_2 is the variance of the reference level on the probe samples
    @test sum(nested_stats.variances[:, 1]) ≈ hierarchy_statistics(probe, ["fine"]).variances[1, 1]

    # An adaptive run from the probe keeps every probe sample on both levels and adds coarse samples
    levels = hierarchy_levels(probe, ["c", "fine"])
    res = mlmc_estimate_adaptive(levels, qois, draw; warm_start = start, tolerance = 0.05, info_level = 0,
        iteration_cost_limit = 1000, nested = true)
    @test res.nested
    @test res.converged
    @test res.weights == start.weights
    @test res.samples[2] >= 32
    @test res.samples[1] > res.samples[2]
    @test res.level_samples[2] ⊆ res.level_samples[1]
    @test res.rmse[1] <= 0.05
    @test abs(res.estimates[1]) < 4 * res.rmse[1] + 0.02
    @test res.warm_start_cost == start.cost
    @test new_cost(res) ≈ store_cost(res.store) - store_cost(probe.store)
    # The same samples split among the levels (independent levels) give a larger error
    split_res = MLMCResult(res.store, ["c", "fine"]; weights = res.weights)
    @test !split_res.nested
    @test split_res.estimates[1] != res.estimates[1]
    @test split_res.rmse[1] > res.rmse[1]

    # Calibration of the error estimate: repeated nested runs from scratch on
    # three levels with plain corrections
    l1 = p -> ([2qf(p) + 0.1p[1]^2], 1.0)
    l2 = p -> ([1.2qf(p) + 0.05p[1]], 10.0)
    l3 = p -> ([qf(p)], 100.0)
    errors = Float64[]
    rmses = Float64[]
    for rep in 1:40
        r = mlmc_estimate_adaptive(Function[l1, l2, l3], qois, draw; tolerance = 0.1, initial_samples = 16,
            info_level = 0, iteration_cost_limit = Inf, nested = true, level_names = ["l1", "l2", "l3"])
        @test r.level_samples[3] ⊆ r.level_samples[2] ⊆ r.level_samples[1]
        push!(errors, r.estimates[1])  # E[Q_3] = 0
        push!(rmses, r.rmse[1])
    end
    @test abs(sum(errors) / length(errors)) < 4 * sqrt(sum(abs2, rmses) / length(rmses) / length(errors))
    @test 0.5 < sqrt(sum(abs2, errors) / length(errors)) / (sum(rmses) / length(rmses)) < 1.6

    # Nested samples need the store
    @test_throws ArgumentError mlmc_estimate_adaptive(levels, qois, draw; tolerance = 0.1, info_level = 0,
        nested = true, keep_samples = false)
end

@testset "Shared draw cost" begin
    rng = MersenneTwister(11)
    draw() = randn(rng, 2)
    qf(p) = sin(p[1]) + p[2]
    coarse = setup -> (p -> ([qf(p) + 0.1p[1]^2], 1.0))
    fine = setup -> (p -> ([qf(p)], 100.0))
    qois = Function[out -> out[1]]
    probe = probe_levels(nothing, ["c" => coarse, "fine" => fine], qois, draw; initial_samples = 16,
        max_samples = 16, prune_factor = Inf, draw_cost = 10.0, info_level = 0)
    # The probe pays the draw once per sample
    @test probe.drawn_cost ≈ 160
    @test probe_cost(probe) ≈ 16 * 101 + 160
    @test probe.ranking.draw_cost == 10
    @test occursin("draw cost 10", sprint(show, MIME"text/plain"(), probe))
    # The draw is added to every level, or once (to the first level) with nested samples
    plain = hierarchy_statistics(probe, ["c", "fine"])
    shared = hierarchy_statistics(probe, ["c", "fine"]; draw_cost = 10)
    @test shared.costs ≈ plain.costs .+ 10
    nested = hierarchy_statistics(probe, ["c", "fine"]; nested = true, draw_cost = 10)
    @test nested.costs ≈ [11.0, 100.0]
    # A cheap coarse level gains less when every sample pays for the draw
    @test shared.speedup[1] < plain.speedup[1]
    # Saved and loaded with the probe
    path = joinpath(mktempdir(), "probe.jls")
    save_probe(path, probe)
    @test load_probe(path).drawn_cost ≈ 160

    # MLMC adds the draw to the cost of the run, once per new sample
    levels = [p -> [qf(p) + 0.1p[1]^2], p -> [qf(p)]]
    r0 = mlmc_estimate_adaptive(levels, qois, draw; tolerance = 0.05, cost_per_level = [1.0, 101.0],
        initial_samples = 10, info_level = 0)
    r = mlmc_estimate_adaptive(levels, qois, draw; tolerance = 0.05, cost_per_level = [1.0, 101.0],
        initial_samples = 10, draw_cost = 10.0, info_level = 0)
    @test r.cost ≈ sum(r.samples .* [1.0, 101.0]) + 10 * sum(r.samples)
    # and allocates more samples to the dearer coarse level relative to the fine one
    @test r.samples[1] / r.samples[2] < r0.samples[1] / r0.samples[2]
    rn = mlmc_estimate_adaptive(levels, qois, draw; tolerance = 0.05, cost_per_level = [1.0, 100.0],
        initial_samples = 10, draw_cost = 10.0, nested = true, info_level = 0)
    @test rn.cost ≈ 1.0 * rn.samples[1] + 100.0 * rn.samples[2] + 10 * rn.samples[1]
end

@testset "Variance fraction" begin
    qf(p) = sin(p[1]) + p[2]
    levels = [p -> [qf(p) + 0.1p[1]^2], p -> [qf(p)]]
    qois = Function[out -> out[1]]
    run(f; kw...) = (rng = MersenneTwister(3); mlmc_estimate_adaptive(levels, qois, () -> randn(rng, 2);
        tolerance = 0.02, cost_per_level = [1.0, 50.0], initial_samples = 20, max_iterations = 50,
        iteration_cost_limit = Inf, variance_fraction = f, info_level = 0, kw...))
    half, full = run(0.5), run(1.0)
    # The full budget needs about half the samples, and its RMSE reaches the tolerance itself
    @test 0.35 < sum(full.samples) / sum(half.samples) < 0.65
    @test full.rmse[1] <= 0.02 * 1.05
    @test half.rmse[1] <= 0.02 / sqrt(2) * 1.05
    fn = run(1.0; nested = true)
    @test fn.rmse[1] <= 0.02 * 1.05
    @test_throws ArgumentError run(0.0)
end

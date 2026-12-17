using Test, Random
using MultilevelMonteCarlo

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
    @test hierarchy_statistics(probe, ["h=1/2"]).names == ["h=1/2", "fine"]
    # Hand-made adjustments: reordering the suggestion makes it worse
    rev = hierarchy_statistics(probe, reverse(names[1:end-1]))
    @test length(names) == 2 || rev.score < best.score
    @test_throws ArgumentError hierarchy_statistics(probe, ["broken"])
    # Trying every ordering finds at least as good a hierarchy
    @test first(rank_hierarchies(probe; ordering = :any)).score >= best.score - 1e-12
    # The mean objective is at least the worst
    @test first(rank_hierarchies(probe; objective = :mean)).score >= best.score - 1e-12

    # Reactivating a discarded level evaluates it on the samples it missed
    activate_levels!(probe, ["noise"])
    probe_levels!(probe, draw; batch = 4, max_samples = length(probe.params) + 4, info_level = 0)
    @test length(probe.values[findfirst(==("noise"), probe.names)]) == length(probe.params)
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

    # The probe stops once the best hierarchy is unchanged over stable_batches batches
    # (max_levels = 2 so that it does not stop because every level is in the best hierarchy)
    lv = ["h=1/2" => level_h(1 / 2), "h=1/4" => level_h(1 / 4), "h=1/8" => level_h(1 / 8), "fine" => level_h(1 / 16)]
    p5 = probe_levels(nothing, lv, qois, draw; initial_samples = 16, batch_size = 8, max_samples = 400,
        prune_factor = Inf, max_levels = 2, info_level = 0)
    @test 24 <= length(p5.params) < 400
    p6 = probe_levels(nothing, lv, qois, draw; initial_samples = 16, batch_size = 8, max_samples = 64,
        prune_factor = Inf, max_levels = 2, stable_batches = nothing, info_level = 0)
    @test length(p6.params) == 64
    @test_throws ArgumentError probe_levels(nothing, lv, qois, draw; stable_batches = 0, info_level = 0)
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
    @test length(probe.outputs[1]) == 12

    # Loading without constructors gives the data only
    data = load_probe(path)
    @test data.values == probe.values
    @test hierarchy_statistics(data, ["h=1/2"]).score ≈ hierarchy_statistics(probe, ["h=1/2"]).score
    @test_throws ArgumentError hierarchy_levels(data, ["h=1/2"])
    # The cache is continued, not restarted
    probe2 = probe_levels(nothing, constructors, qois, draw; initial_samples = 6, max_samples = 18,
        cache = path, info_level = 0, prune_factor = Inf)
    @test length(probe2.params) == 18
    @test probe2.values[3][1:12] == probe.values[3]
    @test_throws ArgumentError probe_levels(nothing, ["other" => counted("x", 1)], qois, draw; cache = path, info_level = 0)

    # Equal split: every sample is used by exactly one level
    names = ["h=1/2", "h=1/4"]
    warm = mlmc_warm_start(probe2, names)
    @test warm.names == ["h=1/2", "h=1/4", "fine"]
    @test [a[1].n for a in warm.accs] == [6, 6, 6]
    q(i, s, j) = probe2.values[i][s][j]
    @test warm.accs[2][1].mean ≈ sum(q(2, s, 1) - q(1, s, 1) for s in 2:3:18) / 6
    @test warm.accs[1][3].mean ≈ sum(sum(abs2, probe2.values[1][s]) for s in 1:3:18) / 6
    @test [c.mean for c in warm.costs] ≈ [4, 4 + 16, 16 + 64]
    @test all(c -> c.n == 18, warm.costs)
    # Optimal split puts more samples on the cheap level
    wopt = mlmc_warm_start(probe2, names; split = :optimal)
    @test sum(a[1].n for a in wopt.accs) == 18
    @test wopt.accs[1][1].n > wopt.accs[3][1].n >= 2
    # variance_qoi on the outputs
    wv = mlmc_warm_start(probe2, names; variance_qoi = out -> out[1])
    @test wv.accs[1][3].mean ≈ wv.accs[1][1].mean
    @test_throws ArgumentError mlmc_warm_start(probe2, ["h=1/2", "h=1/4", "fine", "fine"])

    # Adaptive MLMC from the warm start: no warm-up evaluations
    levels = hierarchy_levels(probe2, names)
    before = copy(calls)
    est, n = mlmc_estimate_adaptive(levels, qois, draw; warm_start = warm, tolerance = 0.05,
        info_level = 0, iteration_cost_limit = 1000)
    @test all(n .>= 6)
    @test isapprox(est[1], sum(probe2.values[3][s][1] for s in 1:18) / 18; atol = 0.5)
    # min_samples tops the warm-started levels up before the first allocation
    calls_min = copy(calls)
    est, n = mlmc_estimate_adaptive(levels, qois, draw; warm_start = warm, min_samples = 9, tolerance = 1e6,
        info_level = 0)
    @test n == [9, 9, 9]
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

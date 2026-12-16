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
end

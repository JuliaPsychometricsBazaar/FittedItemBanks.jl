using Test, FittedItemBanks
using Distributions: Normal, Logistic

@testset "linear model names" begin
    for a in ([1.5], [1.5;;], [1.5; 0.5;;])
        base = ItemBank2PL([0.0], a)
        suffix = a isa AbstractVector ? "" : " MIRT $(size(a, 1))D"
        for (g, s, name) in ((nothing, nothing, "2PL"), (0.25, nothing, "3PL"),
                (nothing, [0.1], "3PLu"), (nothing, 0.0, "3PLu"), ([0.0], 0.0, "4PL"))
            bank = GuessAndSlipItemBank(base; guesses = g, slips = s)
            for x in (bank, reparameterize(SlopeIntercept, bank))
                @test model_description(x; format = :short) == name * suffix
                @test model_description(x; format = :slug) == lowercase(replace(name * suffix, ' ' => '_'))
                @test occursin("slipping", model_description(x)) == !isnothing(s)
                @test occursin("guessing", model_description(x)) == !isnothing(g)
            end
        end
    end
end

@testset "links" begin
    p = SlopeIntercept([0.0], [1.0])
    steps = Thresholds([0.0])
    for (dist, binary, graded) in ((Logistic(), "2PL", "GRM"), (Normal(), "2PNO", "Probit GRM"),
            (FittedItemBanks.normal_scaled_logistic, "2PLN", "Normal-scaled logistic GRM"),
            (Logistic(1, 2), "Linear Logistic", "Logistic GRM"))
        @test model_description(CdfItemBank(dist, p); format = :short) == binary
        @test model_description(GRMItemBank(steps; distribution = dist); format = :short) == graded
    end
end

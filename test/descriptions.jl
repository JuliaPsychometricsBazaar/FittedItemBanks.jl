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

struct UnknownPredictor end
FittedItemBanks.DomainType(::UnknownPredictor) = OneDimContinuousDomain()

struct NamedPredictor end
FittedItemBanks.DomainType(::NamedPredictor) = OneDimContinuousDomain()
FittedItemBanks.predictor_description(::NamedPredictor) =
    (; short = "Cubic", long = "cubic polynomial", slug = "degree_3")

@testset "composed scores" begin
    projection = LinearProjection([1.0; 0.4; 1.5;;])
    curve = MonotonicPolynomial([0.0], [[1.0, 0.0, 1.0]])
    score = ComposedPredictor(curve, projection)
    steps = ComposedPredictor(Thresholds([-0.5, 0.5]), score)
    categories = ComposedPredictor(NominalScores([[1, 3]], [[0.1, 0.2]]), score)
    for (bank, name) in ((GRMItemBank(steps), "GRM"),
            (GRMItemBank(steps; distribution = Normal()), "Probit GRM"),
            (GPCMItemBank(steps), "GPCM"), (NominalItemBank(categories), "Nominal"),
            (CdfItemBank(Logistic(), score), "Logistic"))
        @test model_description(bank; format = :short) == "Monopoly $name MIRT 3D"
        @test occursin("monotonic polynomial applied to linear projection", model_description(bank))
        @test model_description(bank; format = :slug) ==
              "monopoly_$(lowercase(replace(name, ' ' => '_')))_mirt_3d"
    end
    nested = ComposedPredictor(curve, score)
    @test model_description(CdfItemBank(Normal(), nested); format = :slug) ==
          "monopoly_of_monopoly_probit_mirt_3d"
end

@testset "custom and unnamed predictors" begin
    @test model_description(CdfItemBank(Logistic(), UnknownPredictor()); format = :short) ==
          "UnknownPredictor Logistic"
    custom = CdfItemBank(Logistic(), NamedPredictor())
    @test model_description(custom; format = :short) == "Cubic Logistic"
    @test model_description(custom; format = :slug) == "degree_3_logistic"
    @test occursin("cubic polynomial", model_description(custom))
    @test model_description(ResponseItemBank(Softmax(), Thresholds([1.0, 2.0])); format = :short) ==
          "Thresholds Softmax"
end

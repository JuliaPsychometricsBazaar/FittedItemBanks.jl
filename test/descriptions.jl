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

@testset "storage and asymptote wrappers" begin
    base = ItemBank2PL([0.0], [1.0; 2.0;;])
    upper = GuessAndSlipItemBank(base; slips = 0.1)
    for bank in (LogItemBank(upper), GuessAndSlipItemBank(LogItemBank(base); slips = 0.1))
        for format in (:short, :long, :slug)
            @test model_description(bank; format) == model_description(upper; format)
        end
        summary = sprint(FittedItemBanks.power_summary, bank)
        @test occursin("Slipping: shared", summary)
        @test occursin("Probability representation: logarithmic", summary)
        @test occursin("Domain dimensions: 2", summary)
    end
    nonlinear = CdfItemBank(Normal(), MonotonicPolynomial([0.0], [[1.0]]))
    wrapped = GuessAndSlipItemBank(nonlinear; guesses = [0.2], slips = 0.1)
    @test model_description(wrapped; format = :short) == "Monopoly Probit + guessing + slipping"
    @test model_description(wrapped; format = :slug) == "monopoly_probit_guessing_slipping"
end

@testset "grids and smoothers" begin
    grid = DichotomousPointsItemBank([0.0, 1.0], [0.3; 0.7;;])
    cached = DichotomousPointsWithLogsItemBank(grid)
    @test model_description(grid; format = :short) == "Sampled binary"
    @test model_description(cached; format = :slug) == "sampled_binary"
    @test occursin("Cached log probabilities", sprint(FittedItemBanks.power_summary, cached))
    for (smoother, name) in ((NearestNeighborSmoother(), "Nearest-neighbor"),
            (KernelSmoother(FittedItemBanks.gauss_kern, [1.0]), "Gaussian kernel"),
            (KernelSmoother(FittedItemBanks.uni_kern, [1.0]), "Uniform kernel"),
            (KernelSmoother(FittedItemBanks.quad_kern, [1.0]), "Quadratic kernel"))
        bank = DichotomousSmoothedItemBank(cached, smoother)
        @test model_description(bank; format = :short) == "$name binary"
        @test occursin("Smoother: $name", sprint(FittedItemBanks.power_summary, bank))
    end
end

@testset "nested predictor summary" begin
    projection = LinearProjection([1.0 0.5; 1.0 -0.5])
    curve = MonotonicPolynomial([0.0, 0.5], [[1.0], [2.0]])
    steps = ComposedPredictor(Thresholds([[0.0], [1.0, 2.0]]), ComposedPredictor(curve, projection))
    summary = sprint(FittedItemBanks.power_summary, GPCMItemBank(steps))
    @test occursin("Number of response categories: 2–3", summary)
    @test occursin("Response function: Softmax", summary)
    @test occursin("Predictor:\n    Cumulative scores\n      Thresholds\n        Monotonic polynomial\n          Linear projection", summary)
end

struct BareBank <: AbstractItemBank end
struct BarePredictor end

@testset "optional metadata and link precision" begin
    for (bank, name) in ((BareBank(), "BareBank"), (LogItemBank(BareBank()), "BareBank"),
            (CdfItemBank(Logistic(), BarePredictor()), "BarePredictor Logistic"))
        @test model_description(bank; format = :short) == name
        @test startswith(sprint(FittedItemBanks.power_summary, bank), model_description(bank))
    end
    scaled = CdfItemBank(FittedItemBanks.normal_scaled_logistic, SlopeIntercept([0.0], [1.0]))
    @test model_description(FittedItemBanks.convert_parameter_type(Float32, scaled); format = :short) == "2PLN"
end

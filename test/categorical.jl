using Test, FittedItemBanks
using BSplines: BSplineBasis
using Distributions: Logistic, Normal, cdf, ccdf
using FittedItemBanks: subset, subset_view, convert_parameter_type
using ForwardDiff: gradient

@testset "one score, two categorical models" begin
    projection = LinearProjection([2.0, 0.5])
    steps = ComposedPredictor(Thresholds([[-1.0, 1.0], [0.25]]), projection)
    grm = ResponseItemBank(CumulativeCdf(Logistic()), steps)
    logits = ComposedPredictor(CumulativeScores(), steps)
    gpcm = ResponseItemBank(Softmax(), logits)
    @test GRMItemBank(steps) === grm
    @test GPCMItemBank(steps) === gpcm
    @test steps(1, 0.25) == [1.5, -0.5]
    @test logits(1, 0.25) == [0.0, 1.5, 1.0]
    @test ScoreType(projection) isa ScalarScore
    @test ScoreType(steps) isa VectorScore
    @test ScoreType(logits) isa VectorScore
    for bank in (grm, gpcm)
        @test DomainType(bank) isa OneDimContinuousDomain
        @test ResponseType(bank) isa MultinomialResponse
        @test responses(ItemResponse(bank, 1)) == 1:3
        @test responses(ItemResponse(bank, 2)) == 1:2
        @test item_params(bank, 1) == item_params(steps, 1)
    end
    binary = ResponseItemBank(BinaryCdf(Logistic()), SlopeIntercept([0.25], [0.5]))
    @test binary isa CdfItemBank
    @test ResponseType(binary) isa BooleanResponse
    for θ in (-2.0, 0.25, 1.0)
        q1, q2 = cdf.(Logistic(), [2θ + 1, 2θ - 1])
        @test resp_vec(ItemResponse(grm, 1), θ) ≈ [1 - q1, q1 - q2, q2]
        p = resp_vec(ItemResponse(gpcm, 1), θ)
        @test log.(p[2:end] ./ p[1:(end - 1)]) ≈ steps(1, θ)
        for bank in (grm, gpcm)
            @test resp_vec(ItemResponse(bank, 2), θ) ≈ resp_vec(ItemResponse(binary, 1), θ)
        end
    end
    for ts in ([1.0, -1.0], [1.0, 1.0])
        t = Thresholds(ts)
        @test_throws ArgumentError ResponseItemBank(CumulativeCdf(Logistic()), t)
        @test_throws ArgumentError GRMItemBank(; thresholds = ts, discriminations = [1.0])
        @test sum(resp_vec(ItemResponse(GPCMItemBank(t), 1), 0.0)) ≈ 1
    end
    @test_throws ArgumentError Thresholds(Float64[])
    @test_throws ArgumentError Thresholds([Inf])
    @test_throws ArgumentError CdfItemBank(Logistic(), steps)
    @test_throws ArgumentError ResponseItemBank(Softmax(), projection)
    @test_throws ArgumentError ResponseItemBank(CumulativeCdf(Logistic()), logits)
    @test_throws ArgumentError ComposedPredictor(CumulativeScores(), projection)
    @test_throws ArgumentError ComposedPredictor(projection, steps)
    @test_throws DimensionMismatch ComposedPredictor(Thresholds([1.0]), projection)
end

@testset "shared linear steps and nested categorical predictors" begin
    thresholds = [[-1.0, 1.0], [0.25]]
    for (discriminations, θ) in (([2.0, 0.5], 0.25), ([2.0 0.5; -1.0 1.0], [0.25, 0.5]))
        steps = ComposedPredictor(Thresholds(thresholds), LinearProjection(discriminations))
        @test GRMItemBank(; thresholds, discriminations) === GRMItemBank(steps)
        @test GPCMItemBank(; thresholds, discriminations) === GPCMItemBank(steps)
        @test GRMItemBank(; thresholds, discriminations, distribution = Normal()) ===
              ResponseItemBank(CumulativeCdf(Normal()), steps)
        @test GRMItemBank(steps; distribution = Normal()) ===
              ResponseItemBank(CumulativeCdf(Normal()), steps)

        shifted = ComposedPredictor(steps.outer,
            DifficultyDiscrimination([0.25, -0.75], discriminations))
        for build in (GRMItemBank, GPCMItemBank)
            bank = build(shifted)
            other = reparameterize(SlopeIntercept, bank)
            converted = build === GRMItemBank ? other.predictor : other.predictor.inner
            @test converted.outer === steps.outer
            @test converted.inner isa SlopeIntercept
            for i in eachindex(bank)
                @test resp_vec(ItemResponse(bank, i), θ) ≈ resp_vec(ItemResponse(other, i), θ)
            end
        end
    end
    @test_throws DimensionMismatch GRMItemBank(; thresholds, discriminations = [1.0])
    @test_throws DimensionMismatch GPCMItemBank(; thresholds, discriminations = [1.0])
end

@testset "graded response tails" begin
    for dist in (Normal(), Logistic(0.5, 1.5))
        ir = ItemResponse(ResponseItemBank(CumulativeCdf(dist), Thresholds([-1.0, 1.0])), 1)
        for θ in (-1000.0, -40.0, 0.1, 40.0, 1000.0)
            lp = log_resp_vec(ir, θ)
            @test all(isfinite, lp)
            @test lp == log_resp_vec(ir)(θ)
            @test sum(exp.(lp)) ≈ 1
            if abs(θ) <= 40
                x = big(θ)
                mid = θ > 0 ? ccdf(dist, x - 1) - ccdf(dist, x + 1) :
                      cdf(dist, x + 1) - cdf(dist, x - 1)
                @test lp[2] ≈ log(mid) rtol = 1e-12
            end
        end
    end
end

@testset "nominal scores with consecutive ranks match GPCM steps" begin
    for a in ([1.0, 0.5], [1.0 0.5; -0.5 0.2]),
            cuts in ([[-0.4, 0.6], [0.0, -0.5, 0.2]], [0.1 0.0; -0.3 -0.5; 0.1 0.2])
        # With ranks 1:K, adjacent differences of the logits k * (z + cuts[k])
        # give the GPCM step scores z - thresholds[k].
        columns = cuts isa AbstractMatrix ? eachcol(cuts) : cuts
        ranks = [1:length(c) for c in columns]
        nominal = NominalItemBank(; ranks, discriminations = a, cut_points = columns)
        thresholds = [-diff(eachindex(c) .* c) for c in columns]
        @test thresholds[2] ≈ [1.0, -1.6]
        gpcm = GPCMItemBank(; thresholds, discriminations = a)
        @test startswith(model_description(gpcm; format = :short), "GPCM")
        @test gpcm.predictor.outer isa CumulativeScores
        @test !applicable(GPCMItemBank, a, cuts)
        for i in eachindex(nominal), x in (-1000.0, -0.3, 0.0, 1.0, 1000.0)
            θ = a isa AbstractVector ? x : [x, -0.3x]
            ranked, credit = ItemResponse(nominal, i), ItemResponse(gpcm, i)
            @test responses(ranked) == responses(credit)
            @test resp_vec(ranked, θ) ≈ resp_vec(credit, θ)
            @test log_resp_vec(ranked, θ) ≈ log_resp_vec(credit, θ)
        end
    end
end

@testset "categorical parameters and views" begin
    thresholds = [-1.0 -0.5; 1.0 0.75]
    steps = ComposedPredictor(Thresholds(thresholds), LinearProjection([1.0 2.0; -0.5 0.25]))
    θ = [0.2, 0.3]
    for bank in (ResponseItemBank(CumulativeCdf(Logistic()), steps), GPCMItemBank(steps),
            NominalItemBank(; ranks = [1 1; 2 3], discriminations = steps.inner.weights, cut_points = thresholds))
        copy_bank = subset(bank, [2, 1])
        view_bank = subset_view(bank, [2, 1])
        converted = convert_parameter_type(Float32, bank)
        ir = ItemResponse(bank, 2)
        @test domdims(bank) == 2
        @test DomainType(bank) isa VectorContinuousDomain
        @test eltype(resp_vec(ItemResponse(converted, 2), Float32.(θ))) === Float32
        @test resp_vec(ItemResponse(converted, 2), Float32.(θ)) ≈ resp_vec(ir, θ)
        @test resp_vec(ItemResponse(copy_bank, 1), θ) == resp_vec(ir, θ)
        thresholds[1, 2] -= 0.1
        @test resp_vec(ItemResponse(copy_bank, 1), θ) != resp_vec(ir, θ)
        @test resp_vec(ItemResponse(view_bank, 1), θ) == resp_vec(ir, θ)
        @test all(isfinite, gradient(x -> log_resp(ir, 2, x), θ))
    end
end

@testset "nonlinear step scores and domains" begin
    ts = Thresholds([-1.0, 0.75])
    projection = LinearProjection([-2.0; 0.5;;])
    poly = MonotonicPolynomial([0.1], [[1.0, 0.0, 0.25]])
    spline = BSplinePredictor([BSplineBasis(2, [-1.0, 3.0])], [[-1.0, 2.0]])
    for build in (p -> ResponseItemBank(CumulativeCdf(Normal()), p), GPCMItemBank)
        base = build(ts)
        lo, hi = item_bank_domain(base; thresh = 0.1)
        @test resp(ItemResponse(base, 1), 1, lo) >= 0.9 - 1e-12
        @test resp(ItemResponse(base, 1), 3, hi) >= 0.9 - 1e-12
        scaled = build(ComposedPredictor(ts, LinearProjection([2.0])))
        @test item_bank_domain(scaled; thresh = 0.1) == (lo / 2, hi / 2)
        for curve in (poly, spline)
            steps = ComposedPredictor(ts, ComposedPredictor(curve, projection))
            bank = build(steps)
            θ = [0.5, 0.25]
            ir = ItemResponse(bank, 1)
            @test log_resp_vec(ir)(θ) ≈ log_resp_vec(ItemResponse(base, 1), curve(1, -0.875))
            if curve === spline
                @test item_bank_domain(bank) == ([-1.5, -2.0], [0.5, 6.0])
            else
                low, high = item_bank_domain(bank; thresh = 0.1)
                @test curve(1, -2low[1]) ≈ hi
                @test curve(1, 0.5high[2]) ≈ hi
                @test curve(1, -2high[1]) ≈ lo
                @test curve(1, 0.5low[2]) ≈ lo
            end
        end
    end
end

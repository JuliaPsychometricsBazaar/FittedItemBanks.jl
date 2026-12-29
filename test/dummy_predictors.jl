using Test, Random, FittedItemBanks, FittedItemBanks.DummyData

@testset "dummy predictors" begin
    n = 6
    for kind in (DifficultyDiscrimination, SlopeIntercept, LinearProjection),
            dims in (0, 1, 3)
        args = dims == 0 ? () : (dims,)
        p = dummy_predictor(Xoshiro(42), kind, n, args...)
        @test p isa kind
        @test length(p) == n
        @test domdims(p) == dims
        @test DomainType(p) === (dims == 0 ? OneDimContinuousDomain() : VectorContinuousDomain())
        θ = dims == 0 ? 0.3 : fill(0.3, dims)
        q = dummy_predictor(Xoshiro(42), kind, n, args...)
        @test all(i -> p(i, θ) == q(i, θ), 1:n)
        if kind === SlopeIntercept
            original = dummy_predictor(Xoshiro(42), DifficultyDiscrimination, n, args...)
            @test all(i -> p(i, θ) ≈ original(i, θ), 1:n)
        end
    end
    @test_throws ArgumentError dummy_predictor(LinearProjection, n, 0)
    @test length(dummy_predictor(Thresholds, n)) == n
    @test length(dummy_predictor(MonotonicPolynomial, n, 3).bs[1]) == 7

    for (model, kind) in ((BSplineItemBank, BSplinePredictor),
            (MonopolyItemBank, MonotonicPolynomial))
        bank = dummy_item_bank(Xoshiro(7), model, n)
        p = dummy_predictor(Xoshiro(7), kind, n)
        @test p isa kind
        @test bank isa model
        @test length(bank) == length(p) == n
        @test all(i -> p(i, 0.5) == bank.predictor(i, 0.5), 1:n)
    end
end

@testset "composing dummy predictors" begin
    rng = Xoshiro(7)
    n = 12
    projection = dummy_predictor(rng, LinearProjection, n, 3)
    thresholds = dummy_predictor(rng, Thresholds, n)
    @test all(t -> issorted(t) && allunique(t), thresholds.thresholds)
    steps = ComposedPredictor(thresholds, projection)
    grm, gpcm = GRMItemBank(steps), GPCMItemBank(steps)
    @test grm.predictor === gpcm.predictor.inner
    scores = dummy_predictor(rng, NominalScores, n)
    curve = dummy_predictor(rng, MonotonicPolynomial, n)
    nonlinear = ComposedPredictor(curve, projection)
    nominal = ResponseItemBank(Softmax(), ComposedPredictor(scores, nonlinear))
    for bank in (grm, gpcm, nominal, CdfItemBank(FittedItemBanks.Normal(), nonlinear))
        @test length(bank) == n
        @test domdims(bank) == 3
        for i in eachindex(bank)
            ir = ItemResponse(bank, i)
            p = resp_vec(ir, [0.1, -0.3, 0.2])
            @test length(p) == num_response_categories(ir)
            @test sum(p) ≈ 1
        end
    end
end

using Test, Random, FittedItemBanks, FittedItemBanks.DummyData

@testset "simulate from constructors and existing banks" begin
    n, m = 6, 9
    for (model, args, dims, outcome) in (
            (ItemBank2PL, (), 0, Bool), (ItemBank3PL, (), 0, Bool),
            (ItemBank4PL, (), 0, Bool), (ItemBank2PL, (1,), 1, Bool),
            (ItemBank3PL, (2,), 2, Bool), (ItemBank4PL, (3,), 3, Bool),
            (GRMItemBank, (), 0, Int), (GPCMItemBank, (), 0, Int),
            (NominalItemBank, (), 0, Int), (GRMItemBank, (2,), 2, Int),
            (GPCMItemBank, (1,), 1, Int), (NominalItemBank, (2,), 2, Int))
        @testset "$model $dims" begin
            bank, θ, y = dummy_full(Xoshiro(42), model, args...; num_questions = n, num_testees = m)
            @test length(bank) == n
            @test size(θ) == (dims == 0 ? (m,) : (dims, m))
            @test size(y) == (n, m)
            @test eltype(y) === outcome
            @test all(i -> all(in(responses(ItemResponse(bank, i))), y[i, :]), eachindex(bank))
            rng = Xoshiro(42)
            drawn = dummy_item_bank(rng, model, n, args...)
            @test dummy_abilities(rng, drawn, m) == θ
            @test dummy_responses(rng, drawn, θ) == y
            existing, a, r = dummy_full(Xoshiro(13), bank; num_testees = m)
            @test existing === bank
            rng = Xoshiro(13)
            @test a == dummy_abilities(rng, bank, m)
            @test r == dummy_responses(rng, bank, a)
            @test size(dummy_responses(LogItemBank(bank), a)) == (n, m)
            @test size(last(dummy_full(bank; num_testees = 0))) == (n, 0)
        end
    end
    for kind in (MonotonicPolynomial, BSplinePredictor)
        bank = CdfItemBank(FittedItemBanks.Logistic(), dummy_predictor(Xoshiro(7), kind, n))
        existing, θ, y = dummy_full(Xoshiro(13), bank; num_testees = m)
        @test existing === bank
        @test size(θ) == (m,)
        @test size(y) == (n, m)
        @test eltype(y) === Bool
        rng = Xoshiro(13)
        @test dummy_abilities(rng, bank, m) == θ
        @test dummy_responses(rng, bank, θ) == y
        @test size(dummy_responses(LogItemBank(bank), θ)) == (n, m)
        @test size(last(dummy_full(bank; num_testees = 0))) == (n, 0)
    end
    @test size(last(dummy_full(ItemBank2PL; num_questions = 3))) == (3, 30)
end

@testset "supplied abilities and deterministic outcomes" begin
    scalar = ItemBank2PL([0.0, 0.0], [1.0, -1.0])
    multi = ItemBank2PL([0.0, 0.0], [1.0 -1.0; 1.0 1.0])
    θ = [-1000.0, 1000.0]
    @test dummy_responses(scalar, θ) == Bool[0 1; 1 0]
    @test dummy_responses(multi, [-1000.0 1000.0; 0.0 0.0]) == Bool[0 1; 1 0]
    @test_throws DimensionMismatch dummy_responses(scalar, reshape(θ, 1, :))
    @test_throws DimensionMismatch dummy_responses(multi, θ)
    @test_throws DimensionMismatch dummy_responses(multi, reshape(θ, 1, :))
    @test_throws DimensionMismatch dummy_responses(ItemBank2PL([0.0], [1.0;;]), θ)
    steps = Thresholds([[-100.0, 100.0], [0.0], [-200.0, -100.0, 100.0]])
    for model in (GRMItemBank, GPCMItemBank)
        bank = model(steps)
        @test dummy_responses(Xoshiro(1), bank, [-1000.0, 50.0, 1000.0]) == [1 2 3; 1 2 2; 1 3 4]
    end
end

@testset "sampling wrapped banks" begin
    rng = Xoshiro(1)
    for model in (GRMItemBank, GPCMItemBank, NominalItemBank)
        bank = FittedItemBanks.convert_parameter_type(Float32, dummy_item_bank(rng, model, 10))
        y = dummy_responses(rng, LogItemBank(bank), randn(rng, Float32, 20))
        @test all(i -> all(in(responses(ItemResponse(bank, i))), y[i, :]), eachindex(bank))
    end
    source = dummy_item_bank(rng, ItemBank2PL, 3)
    grid = -6.0:0.1:6.0
    points = convert_dummy_item_bank(DichotomousPointsItemBank, source, grid)
    @test_throws ArgumentError dummy_abilities(rng, points, 4)
    smoothed = convert_dummy_item_bank(DichotomousSmoothedItemBank, source, grid)
    @test size(last(dummy_full(rng, smoothed; num_testees = 4))) == (3, 4)
end

@testset "empirical response frequencies" begin
    rng = Xoshiro(123)
    n = 20_000
    bank = GuessAndSlipItemBank(ItemBank2PL([0.0], [1.0]); guesses = 0.4, slips = 0.1)
    y = dummy_responses(rng, bank, zeros(n))
    @test count(y) / n ≈ 0.65 atol = 0.02
    for bank in (GRMItemBank(Thresholds([-1.0, 1.0])), GPCMItemBank(Thresholds([-1.0, 1.0])),
            NominalItemBank(; ranks = [[2, -1, 0]], discriminations = [1.5], cut_points = [[0.5, 1.0, -0.5]]))
        ir = ItemResponse(bank, 1)
        y = dummy_responses(rng, bank, fill(0.2, n))
        frequencies = [count(==(k), y) / n for k in responses(ir)]
        @test all(isapprox.(frequencies, resp_vec(ir, 0.2); atol = 0.02))
    end
end

using Test
using FittedItemBanks
using FittedItemBanks: SVector

# Evaluate the model directly in higher precision, without the production
# log-density or normalization methods. BigFloat exponentials do not overflow
# or underflow at these abilities.
function nominal_probability_reference(ranks, discriminations, cuts, item, θ)
    setprecision(BigFloat, 256) do
        projection = if θ isa Number
            BigFloat(discriminations[item]) * BigFloat(θ)
        else
            sum(BigFloat.(discriminations[:, item]) .* BigFloat.(θ))
        end
        weights = exp.(BigFloat.(ranks[item]) .*
            (projection .+ BigFloat.(cuts[item])))
        Float64.(weights ./ sum(weights))
    end
end

@testset "finite logits at ordinary and extreme abilities" begin
    cuts = [[-0.4, 0.6], [-0.8, 0.1, 0.9]]
    ranks = [[-1.0, 0.5], [0.0, 2.0, -0.7]]
    for (discriminations, ability) in (([0.7, 1.3], identity), ([0.7 1.3], x -> [x]),
            ([0.7 1.3; -0.2 0.4], x -> [x, -0.3x]))
        for item_ranks in (ranks, [1:length(c) for c in cuts])
            bank = NominalItemBank(; ranks = item_ranks, discriminations, cut_points = cuts)
            for x in (-1000.0, -40.0, -0.7, 0.0, 0.9, 40.0, 1000.0)
                θ = ability(x)
                for item in eachindex(bank)
                    ir = ItemResponse(bank, item)
                    expected = nominal_probability_reference(item_ranks, discriminations, cuts, item, θ)
                    p = resp_vec(ir, θ)
                    @test length(p) == length(expected)
                    @test all(q -> isfinite(q) && 0 <= q <= 1, p)
                    @test sum(p) ≈ 1.0
                    for (j, outcome) in enumerate(responses(ir))
                        @test isapprox(p[j], expected[j]; rtol=1e-12, atol=0)
                        @test resp(ir, outcome, θ) == p[j]
                    end
                end
            end
        end
    end
end

function test_nominal_inference(bank, θ, ::Type{V}) where {V}
    predict = bank.predictor
    for i in eachindex(bank)
        ir = ItemResponse(bank, i)
        @test (@inferred predict(i, θ)) isa V
        p = @inferred resp_vec(ir, θ)
        lp = @inferred log_resp_vec(ir, θ)
        @test p isa V
        @test lp isa V
        @test length(p) == num_response_categories(ir)
        @test exp.(lp) ≈ p
        evaluate = @inferred log_resp_vec(ir)
        @test (@inferred evaluate(θ)) ≈ lp
        for k in responses(ir)
            @test (@inferred resp(ir, k, θ)) == p[k]
            @test (@inferred log_resp(ir, k, θ)) == lp[k]
        end
    end
end

@testset "nominal inference across category storage and ability shapes" begin
    # Both items have the same ItemResponse type but different category counts.
    ranks = [[1, 2], [2, -1, 0]]
    for T in (Float32, Float64)
        cut_points = [T[-0.4, 0.6], T[0.5, 1.0, -0.5]]
        scalar = NominalItemBank(; ranks, cut_points, discriminations = T[0.7, 1.3])
        multi = NominalItemBank(; ranks, cut_points, discriminations = T[0.7 1.3; -0.2 0.4])
        test_nominal_inference(scalar, T(0.25), Vector{T})
        test_nominal_inference(multi, T[0.25, -0.5], Vector{T})
    end

    columns = NominalScores([1 2; 2 -1], [-0.4 0.5; 0.6 1.0])
    test_nominal_inference(NominalItemBank(columns), 0.25, Vector{Float64})
    fixed = NominalScores([SVector(1, 2)], [SVector(-0.4, 0.6)])
    static_bank = NominalItemBank(fixed)
    test_nominal_inference(static_bank, 0.25, SVector{2, Float64})
    ir = ItemResponse(static_bank, 1)
    @test (@inferred FittedItemBanks.minabilresp(ir)) isa SVector{2, Float64}
    @test (@inferred FittedItemBanks.maxabilresp(ir)) isa SVector{2, Float64}
end

@testset "equal logits and single-category items" begin
    # These cases must retain all the mass when every unshifted exponential
    # overflows or underflows, rather than choosing a single winning category.
    bank = NominalItemBank(; ranks = [[1.0, 1.0, 1.0], [1.0]],
        discriminations = [1.0, 1.0], cut_points = [zeros(3), zeros(1)])
    for x in (-1000.0, 1000.0)
        for (item, expected) in ((1, fill(1 / 3, 3)), (2, [1.0]))
            ir = ItemResponse(bank, item)
            @test resp_vec(ir, x) ≈ expected
            for (j, outcome) in enumerate(responses(ir))
                @test resp(ir, outcome, x) ≈ expected[j]
            end
        end
    end
end

@testset "nominal scores and projection" begin
    ranks = [[2, -1, 0], [1, 3]]
    cuts = [[0.5, 1.0, -0.5], [0.1, 0.3]]
    a = [1.5, -0.75]
    scores = NominalScores(ranks, cuts)
    @test ScoreType(scores) isa VectorScore
    @test DomainType(scores) isa OneDimContinuousDomain
    @test scores(1, 2.0) == [5, -3, 0]
    @test item_params(scores, 2) == (; ranks = ranks[2], cut_points = cuts[2])
    @test_throws DimensionMismatch NominalScores(ranks, cuts[1:1])
    @test_throws DimensionMismatch NominalScores([[1, 2]], [[0.0]])
    @test_throws DimensionMismatch NominalScores([Int[]], [Float64[]])
    @test_throws DimensionMismatch NominalItemBank(; ranks, discriminations = [1.0], cut_points = cuts)
    @test_throws ArgumentError ComposedPredictor(scores, scores)

    scalar = NominalItemBank(; ranks, discriminations = a, cut_points = cuts)
    @test scalar === ResponseItemBank(Softmax(), ComposedPredictor(scores, LinearProjection(a)))
    @test item_params(scalar, 2) == (; outer = item_params(scores, 2), inner = (; weights = a[2]))
    @test propertynames(scalar) == (:response_function, :predictor)
    @test scalar.predictor.inner.weights === a
    @test_throws MethodError resp_vec(ItemResponse(scalar, 1), [1.0, 0.0, 2.0])
    @test scalar.predictor.outer.ranks === ranks
    @test scalar.predictor.outer.cut_points === cuts
    for build in ((weights, cuts) -> NominalItemBank(; ranks, discriminations = weights, cut_points = cuts),
            (weights, cuts) -> GPCMItemBank(; thresholds = cuts, discriminations = weights))
        bank = build(a, cuts)
        row = build(reshape(a, 1, :), cuts)
        @test DomainType(bank) isa OneDimContinuousDomain
        @test DomainType(row) isa VectorContinuousDomain
        @test domdims(bank) == 0
        @test domdims(row) == 1
        for i in eachindex(bank)
            ir, row_ir = ItemResponse(bank, i), ItemResponse(row, i)
            @test responses(ir) == responses(row_ir)
            @test item_params(row, i).inner.weights == [a[i]]
            for θ in (-1000.0, -0.5, 0.0, 0.5, 1000.0)
                @test resp_vec(ir, θ) ≈ resp_vec(row_ir, [θ])
                @test log_resp_vec(ir)(θ) ≈ log_resp_vec(row_ir, [θ])
                @test log_resp_vec(ir, θ) ≈ log_resp_vec(row_ir)([θ])
            end
            lo, hi = item_bank_domain(bank; items = [i], thresh = 0.05)
            row_lo, row_hi = item_bank_domain(row; items = [i], thresh = 0.05)
            @test (lo, hi) == (only(row_lo), only(row_hi))
            @test maximum(resp_vec(ir, lo)) >= 0.95 - 1e-12
            @test maximum(resp_vec(ir, hi)) >= 0.95 - 1e-12
        end
    end
    copied = FittedItemBanks.subset(scalar, [2, 1])
    viewed = FittedItemBanks.subset_view(scalar, [2, 1])
    a[2] += 1
    cuts[2][1] += 1
    ranks[2][1] += 1
    @test item_params(viewed, 1) == item_params(scalar, 2)
    @test item_params(copied, 1) ==
        (; outer = (; ranks = [1, 3], cut_points = [0.1, 0.3]), inner = (; weights = -0.75))
end

@testset "nominal endpoint probabilities" begin
    ranks = [[2, -1, 2, 0]]
    cuts = [[0.0, 0.2, log(3) / 2, 0.5]]
    low, high = [0.0, 1.0, 0.0, 0.0], [0.25, 0.0, 0.75, 0.0]
    for a in (2.0, -2.0, 0.0)
        ir = ItemResponse(NominalItemBank(; ranks, discriminations = [a], cut_points = cuts), 1)
        left = @inferred FittedItemBanks.minabilresp(ir)
        right = @inferred FittedItemBanks.maxabilresp(ir)
        @test left ≈ resp_vec(ir, -1000.0)
        @test right ≈ resp_vec(ir, 1000.0)
        if iszero(a)
            @test left == right == resp_vec(ir, 0.0)
            @test item_bank_domain(ir.item_bank) == (-Inf, Inf)
        else
            @test left ≈ (a > 0 ? low : high)
            @test right ≈ (a > 0 ? high : low)
        end
    end
    tied = NominalItemBank(; ranks = [[1, 1]], discriminations = Float32[2], cut_points = [Float32[0, 1]])
    ir = ItemResponse(tied, 1)
    @test (@inferred FittedItemBanks.maxabilresp(ir)) isa Vector{Float32}
    @test FittedItemBanks.minabilresp(ir) == FittedItemBanks.maxabilresp(ir)
    @test item_bank_domain(tied) == (-Inf, Inf)
end

@testset "nonlinear nominal projection" begin
    scores = NominalScores([[1, 3, 2]], [[0.25, -0.5, 0.1]])
    scalar = NominalItemBank(scores)
    @test scalar === ResponseItemBank(Softmax(), scores)
    @test !applicable(NominalItemBank, Thresholds([0.0]))
    curve = MonotonicPolynomial([0.1], [[1.0, 0.0, 0.25]])
    projection = LinearProjection([-2.0; 0.5;;])
    p = ComposedPredictor(curve, projection)
    bank = NominalItemBank(ComposedPredictor(scores, p))
    @test bank === ResponseItemBank(Softmax(), ComposedPredictor(scores, p))
    θ = [0.5, 0.25]
    test_nominal_inference(bank, θ, Vector{Float64})
    @test domdims(bank) == 2
    @test log_resp_vec(ItemResponse(bank, 1))(θ) ≈
          log_resp_vec(ItemResponse(scalar, 1), curve(1, -0.875))
    lo, hi = item_bank_domain(scalar)
    left, right = item_bank_domain(bank)
    @test curve(1, -2left[1]) ≈ hi
    @test curve(1, -2right[1]) ≈ lo
    @test curve(1, 0.5left[2]) ≈ lo
    @test curve(1, 0.5right[2]) ≈ hi
end

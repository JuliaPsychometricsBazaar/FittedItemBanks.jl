using Test, FittedItemBanks
using FittedItemBanks: item_domain, minabilresp, maxabilresp
using Distributions: Logistic, Normal

function check_relative_tails(bank, left, right; mass = 0.1)
    ir = ItemResponse(bank, 1)
    lo, hi = item_bank_domain(bank; thresh = mass)
    @test isfinite(lo) && lo < hi && isfinite(hi)
    tv(p, q) = sum(abs, p .- q) / 2
    tolerance = mass * tv(left, right) + 1e-12
    for δ in (0.0, 1.0, 20.0)
        @test tv(resp_vec(ir, lo - δ), left) <= tolerance
        @test tv(resp_vec(ir, hi + δ), right) <= tolerance
    end
end

@testset "relative transition bounds" begin
    for bank in (ItemBank2PL([0.3], [1.5]), ItemBank3PL([0.3], [1.5], 0.3),
            ItemBank4PL([0.3], [1.5], 0.3, 0.2))
        ir = ItemResponse(bank, 1)
        check_relative_tails(bank, minabilresp(ir), maxabilresp(ir))
    end
    for build in (GRMItemBank, GPCMItemBank)
        check_relative_tails(build(Thresholds([-1.0, 0.5])), [1, 0, 0], [0, 0, 1])
    end
    # Ties at both extremes, with unequal conditional probabilities.
    for a in (1.0, -1.0)
        bank = NominalItemBank(; ranks = [[-1, -1, 0, 1, 1]],
            cut_points = [[0.0, -log(2), 0.0, 0.0, log(3)]], discriminations = [a])
        left, right = [1/3, 2/3, 0, 0, 0], [0, 0, 0, 1/4, 3/4]
        check_relative_tails(bank, a > 0 ? left : right, a > 0 ? right : left)
    end
end

@testset "scalar score preimages" begin
    for p in (DifficultyDiscrimination([0.3], [-2.0]), SlopeIntercept([0.2], [-2.0]),
            LinearProjection([-2.0]))
        bank = CdfItemBank(Normal(0.2, 1.5), p)
        check_relative_tails(bank, [0, 1], [1, 0])
        curve = MonotonicPolynomial([0.4], [[1.0, 0.0, 0.5]])
        check_relative_tails(CdfItemBank(Logistic(), ComposedPredictor(curve, p)),
            [0, 1], [1, 0])
    end
    for a in (-2.0, 0.0, 2.0)
        ir = ItemResponse(CdfItemBank(Logistic(), SlopeIntercept([0.5], [a])), 1)
        @test minabilresp(ir) ≈ resp_vec(ir, -1000.0)
        @test maxabilresp(ir) ≈ resp_vec(ir, 1000.0)
        iszero(a) && @test item_bank_domain(ir.item_bank) == (-Inf, Inf)
    end
    for build in (GRMItemBank, GPCMItemBank)
        bank = build(; thresholds = [-0.5, 1.0], discriminations = [-1.0])
        check_relative_tails(bank, [0, 0, 1], [1, 0, 0])
    end
end

@testset "coordinate slices and orthogonal projections" begin
    r = [1.0, 0.5]
    a = [1.0; -2.0;;]
    for projection in (LinearProjection(a), DifficultyDiscrimination([0.3], a),
            SlopeIntercept([0.2], a))
        poly = MonotonicPolynomial([0.25], [[1.0, 0.0, 0.5]])
        for p in (projection, ComposedPredictor(poly, projection),
                ComposedPredictor(LinearProjection([-1.5]), projection))
            bank = CdfItemBank(Logistic(), p)
            ir = ItemResponse(bank, 1)
            lo, hi = item_domain(ir; reference_point = r, mass = 0.1)
            @test resp(ir, lo) ≈ 0.1
            @test resp(ir, hi) ≈ 0.9
            for point in (lo, hi)
                @test point[2] - r[2] ≈ -2 * (point[1] - r[1])
            end
            left, right = item_bank_domain(bank; reference_point = r, thresh = 0.1)
            for d in eachindex(r)
                probs = [resp(ir, [j == d ? x : r[j] for j in eachindex(r)])
                         for x in (left[d], right[d])]
                @test sort(probs) ≈ [0.1, 0.9]
            end
        end
    end

    for bank in (GRMItemBank(; thresholds = [-0.5, 0.2], discriminations = a),
            GPCMItemBank(; thresholds = [0.2, -0.5], discriminations = a),
            NominalItemBank(; ranks = [[1, 0, 2]], cut_points = [[0.2, 0.1, 0.3]],
                discriminations = a))
        ir = ItemResponse(bank, 1)
        lo, hi = item_bank_domain(bank; reference_point = r, thresh = 0.1)
        for point in ([lo[1], r[2]], [hi[1], r[2]], [r[1], lo[2]], [r[1], hi[2]])
            @test maximum(resp_vec(ir, point)) >= 0.9 - 1e-12
        end
    end
    @test r == [1.0, 0.5]
end

@testset "domains through wrappers" begin
    base = ItemBank2PL([0.3], [1.5])
    wrapped = GuessAndSlipItemBank(LogItemBank(ItemBank4PL([0.3], [1.5], 0.3, 0.2));
        guesses = 0.1, slips = 0.1)
    check_relative_tails(wrapped, [0.66, 0.34], [0.26, 0.74])
    for bank in (LogItemBank(base), wrapped, LogItemBank(wrapped))
        @test item_bank_domain(bank; thresh = 0.2) == item_bank_domain(base; thresh = 0.2)
    end
    for a in ([1.5], [1.5; -1.0;;])
        constant = LogItemBank(ItemBank4PL([0.3], a, 0.8, 0.2))
        lo, hi = item_bank_domain(constant)
        if a isa AbstractVector
            @test (lo, hi) == (-Inf, Inf)
        else
            @test lo == fill(-Inf, 2) && hi == fill(Inf, 2)
            @test item_domain(ItemResponse(constant, 1); reference_point = zeros(2)) === nothing
        end
    end
    r = [1.0, -0.5]
    mirt = ItemBank2PL([0.3], [1.5; -1.0;;])
    nested = LogItemBank(GuessAndSlipItemBank(LogItemBank(mirt); guesses = 0.3, slips = 0.2))
    @test item_bank_domain(nested; reference_point = r) == item_bank_domain(mirt; reference_point = r)
    lo, hi = item_domain(ItemResponse(nested, 1); reference_point = r, mass = 0.1)
    @test Float64(resp(ItemResponse(nested, 1), lo)) ≈ 0.35
    @test Float64(resp(ItemResponse(nested, 1), hi)) ≈ 0.75
    for bank in (GRMItemBank(; thresholds = [-0.5, 1.0], discriminations = [1.0]),
            GPCMItemBank(; thresholds = [-0.5, 1.0], discriminations = [1.0; -1.0;;]))
        @test item_bank_domain(LogItemBank(bank)) == item_bank_domain(bank)
    end
    points = DichotomousPointsItemBank([-3.0, 0.0, 2.0], [0.1; 0.6; 0.9;;])
    smooth = DichotomousSmoothedItemBank(points, NearestNeighborSmoother())
    @test item_bank_domain(GuessAndSlipItemBank(LogItemBank(smooth); guesses = 0.1)) == (-3, 2)
end

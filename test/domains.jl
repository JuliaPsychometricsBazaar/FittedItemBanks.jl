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

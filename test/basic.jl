using Random
using BSplines
using FittedItemBanks
using FittedItemBanks: params_per_item, subset, minabilresp, maxabilresp
using FittedItemBanks.DummyData

function test_item_bank(item_bank)
    rng = Random.Xoshiro(42)
    for idx in eachindex(item_bank)
        if DomainType(item_bank) isa OneDimContinuousDomain
            theta = randn(rng)
        else
            theta = randn(rng, domdims(item_bank))
        end
        resp = resp_vec(ItemResponse(item_bank, idx), theta)
        @test isapprox(sum(resp), 1.0)
        if ResponseType(item_bank) isa BooleanResponse
            @test length(resp) == 2
        end
    end
end

function test_bounds(lo::AbstractVector, hi, bound)
    for (l, h) in zip(lo, hi)
        test_bounds(l, h, bound)
    end
end

function test_bounds(lo, hi, bound)
    @test lo < hi
    @test -bound < lo < 0 < hi < bound
end

function test_domain(
        item_bank; bound = 10, with_zero_symmetric = false, with_thresh = false)
    domain = item_bank_domain(item_bank)
    @test length(domain) == 2
    test_bounds(domain[1], domain[2], bound)
    if with_zero_symmetric || with_thresh
        thresh = []
        if with_thresh
            push!(thresh, :thresh => 0.2)
        end
        domain = item_bank_domain(
            item_bank; zero_symmetric = with_zero_symmetric, thresh...)
        @test length(domain) == 2
        test_bounds(domain[1], domain[2], bound)
    end
end

@testset "dummy binary banks" begin
    for (model, dims, ppi) in ((ItemBank2PL, 0, 2), (ItemBank3PL, 0, 3), (ItemBank4PL, 0, 4),
            (ItemBankMirt2PL, 2, 2), (ItemBankMirt3PL, 2, 3), (ItemBankMirt4PL, 2, 4))
        @testset "$model" begin
            args = dims == 0 ? () : (dims,)
            bank = dummy_item_bank(Xoshiro(42), model, 4, args...)
            @test length(bank) == 4
            @test DomainType(bank) === (dims == 0 ? OneDimContinuousDomain() : VectorContinuousDomain())
            @test domdims(bank) == dims
            @test ResponseType(bank) === BooleanResponse()
            @test params_per_item(bank) == length(item_params(bank, 1)) == ppi
            @test startswith(spec_description_short(bank), "$(ppi)PL")
            test_item_bank(bank)
            test_domain(bank; with_zero_symmetric = true, with_thresh = ppi == 2)
            @test length(subset(bank, [1, 3])) == 2
            ir = ItemResponse(bank, 1)
            @test 0 <= resp(ir, dims == 0 ? 0.5 : fill(0.5, dims)) <= 1
            if dims == 0
                @test length(minabilresp(ir)) == length(maxabilresp(ir)) == 2
            end
        end
    end
    @test length(dummy_item_bank(ItemBank2PL, 3)) == 3
    @test_throws ArgumentError dummy_item_bank(ItemBankMirt2PL, 3, 0)
end

@testset "dummy categorical banks" begin
    for (model, label) in ((GRMItemBank, "GRM"), (GPCMItemBank, "GPCM"),
            (NominalItemBank, "Nominal")), dims in (0, 1, 2)
        @testset "$model, dims=$dims" begin
            args = dims == 0 ? () : (dims,)
            bank = dummy_item_bank(Xoshiro(42), model, 4, args...)
            @test length(bank) == 4
            @test DomainType(bank) === (dims == 0 ? OneDimContinuousDomain() : VectorContinuousDomain())
            @test domdims(bank) == dims
            @test ResponseType(bank) === MultinomialResponse()
            @test spec_description_short(bank) == (dims == 0 ? label : "$label MIRT $(dims)D")
            @test occursin("Number of response categories", sprint(FittedItemBanks.power_summary, bank))
            test_item_bank(bank)
            test_domain(bank; bound = 20, with_zero_symmetric = true, with_thresh = true)
            @test length(subset(bank, [1, 3])) == 2
            ir = ItemResponse(bank, 1)
            @test 2 <= num_response_categories(ir) <= 5
            @test 0 <= resp(ir, 1, dims == 0 ? 0.5 : fill(0.5, dims)) <= 1
            if dims == 0 && model === NominalItemBank
                @test length(minabilresp(ir)) == length(maxabilresp(ir)) == num_response_categories(ir)
            end
        end
    end
end

@testset "MonopolyItemBank" begin
    item_bank = dummy_item_bank(
        Random.Xoshiro(42),
        MonopolyItemBank,
        4,
        3
    )
    test_item_bank(item_bank)
    test_domain(item_bank)
end

@testset "BSplineItemBank" begin
    item_bank = dummy_item_bank(
        Random.Xoshiro(42),
        BSplineItemBank,
        4
    )
    test_item_bank(item_bank)
    test_domain(item_bank)
end

@testset "DichotomousSmoothedItemBank" begin
    rng = Random.Xoshiro(42)
    source_bank = dummy_item_bank(rng, ItemBank2PL, 4)
    item_bank = convert_dummy_item_bank(
        DichotomousSmoothedItemBank,
        source_bank,
        range(-6.0, 6.0; length = 121);
        bandwidth = 0.4
    )

    @test ItemResponse(item_bank, 1) isa ItemResponse{
        DichotomousSmoothedItemBank{
            DichotomousPointsItemBank{Vector{Float64}},
            KernelSmoother{typeof(FittedItemBanks.gauss_kern)}
        }
    }
    test_item_bank(item_bank)
    test_domain(item_bank)
    @test length(subset(item_bank, [1, 3])) == 2

    ir = ItemResponse(item_bank, 1)
    @test 0 <= resp(ir, 0.5) <= 1
    @test length(minabilresp(ir)) == length(maxabilresp(ir)) ==
          num_response_categories(ir)
end

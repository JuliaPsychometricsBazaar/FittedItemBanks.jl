using PrecompileTools: @setup_workload, @compile_workload

@setup_workload begin
    using Random: Xoshiro

    for (model, args) in (
            (ItemBank2PL, ()), (ItemBank3PL, ()), (ItemBank4PL, ()),
            (ItemBank2PL, (2,)), (ItemBank3PL, (2,)), (ItemBank4PL, (2,)),
            (GRMItemBank, ()), (GRMItemBank, (2,)),
            (GPCMItemBank, ()), (GPCMItemBank, (2,)),
            (NominalItemBank, ()), (NominalItemBank, (2,)))
        @compile_workload begin
            bank = DummyData.dummy_item_bank(Xoshiro(42), model, 2, args...)
            θ = DomainType(bank) isa OneDimContinuousDomain ? 0.0 : zeros(domdims(bank))
            resp_vec(ItemResponse(bank, 1), θ)
        end
    end

    for kind in (MonotonicPolynomial, BSplinePredictor)
        @compile_workload begin
            p = DummyData.dummy_predictor(Xoshiro(42), kind, 2)
            resp_vec(ItemResponse(CdfItemBank(std_logistic, p), 1), 0.0)
        end
    end
end

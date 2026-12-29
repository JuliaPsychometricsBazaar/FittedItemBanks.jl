using PrecompileTools: @setup_workload, @compile_workload

@setup_workload begin
    using Random: Xoshiro

    for (model, args) in (
            (ItemBank2PL, ()), (ItemBank3PL, ()), (ItemBank4PL, ()),
            (ItemBankMirt2PL, (2,)), (ItemBankMirt3PL, (2,)), (ItemBankMirt4PL, (2,)),
            (GRMItemBank, ()), (GRMItemBank, (2,)),
            (GPCMItemBank, ()), (GPCMItemBank, (2,)),
            (NominalItemBank, ()), (NominalItemBank, (2,)),
            (MonopolyItemBank, (2,)), (BSplineItemBank, ()))
        @compile_workload begin
            bank = DummyData.dummy_item_bank(Xoshiro(42), model, 2, args...)
            θ = DomainType(bank) isa OneDimContinuousDomain ? 0.0 : zeros(domdims(bank))
            resp_vec(ItemResponse(bank, 1), θ)
        end
    end
end

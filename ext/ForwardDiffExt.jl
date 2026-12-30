module ForwardDiffExt

import FittedItemBanks
import ForwardDiff
using DifferentiationInterface: AutoForwardDiff

FittedItemBanks._ad_backend(::Nothing) = AutoForwardDiff()

end

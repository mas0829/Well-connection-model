"""Differentiable oil-water physics residual constraints for neural operators."""

from pymrst.torch_physics.dataset import (
    generate_surrogate_sample,
    load_surrogate_dataset,
    save_surrogate_dataset,
)
from pymrst.torch_physics.fluid import CompiledFluidSpec, compile_fluid_spec
from pymrst.torch_physics.hybrid_bridge import (
    TorchHybridResidualModule,
    export_hybrid_mlp_weights,
    load_hybrid_weights_npz,
    reconstruct_smooth_mlp,
    save_hybrid_weights_npz,
)
from pymrst.torch_physics.projection import (
    active_mask_3d,
    active_to_grid,
    grid_to_active,
    infer_saturation_bounds,
    project_physical_bounds,
)
from pymrst.torch_physics.residuals import (
    OilWaterPhysicsResiduals,
    WellLossSpec,
    extract_well_spec,
)
from pymrst.torch_physics.torch_layer import (
    TORCH_AVAILABLE,
    OilWaterPhysicsLoss,
    PhysicalFeasibilityLayer,
    TorchADIFluid,
    torch_interp1d,
)

__all__ = [
    "TORCH_AVAILABLE",
    "CompiledFluidSpec",
    "compile_fluid_spec",
    "infer_saturation_bounds",
    "project_physical_bounds",
    "active_mask_3d",
    "active_to_grid",
    "grid_to_active",
    "WellLossSpec",
    "extract_well_spec",
    "OilWaterPhysicsResiduals",
    "torch_interp1d",
    "TorchADIFluid",
    "PhysicalFeasibilityLayer",
    "OilWaterPhysicsLoss",
    "generate_surrogate_sample",
    "save_surrogate_dataset",
    "load_surrogate_dataset",
    "export_hybrid_mlp_weights",
    "save_hybrid_weights_npz",
    "load_hybrid_weights_npz",
    "reconstruct_smooth_mlp",
    "TorchHybridResidualModule",
]

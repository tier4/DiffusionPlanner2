"""Dion Muon for hidden matrices with AdamW parameter groups for the rest."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from dion import Muon
from dion.cuda_graph import CudaGraphOptimizer

ParamEntry = tuple[str, nn.Parameter]
ParamGroups = dict[str, list[ParamEntry]]

NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
"""Coefficients of the quintic Newton-Schulz iteration, from Keller Jordan's Muon."""

NS_STEPS = 5

NO_DECAY_MODULES = (
    nn.LayerNorm,
    nn.GroupNorm,
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
    nn.Embedding,
)
"""Affine normalization parameters and lookup tables are optimized without decay."""


def classify_params(
    model: nn.Module, output_layers: Sequence[nn.Module]
) -> ParamGroups:
    """Classify trainable parameters into Muon and AdamW groups.

    Args:
        model: Model to optimize.
        output_layers: Layers optimized with AdamW instead of Muon.

    Returns:
        Named parameters by group.
    """
    groups: ParamGroups = {
        "muon": [],
        "adamw_decay": [],
        "adamw_no_decay": [],
    }
    output_parameter_ids = {
        id(parameter)
        for layer in output_layers
        for parameter in layer.parameters()
        if parameter.requires_grad
    }

    for module_name, module in model.named_modules():
        no_decay_module = isinstance(module, NO_DECAY_MODULES)
        for param_name, parameter in module.named_parameters(recurse=False):
            if not parameter.requires_grad:
                continue
            name = f"{module_name}.{param_name}" if module_name else param_name

            if no_decay_module or parameter.ndim <= 1:
                groups["adamw_no_decay"].append((name, parameter))
            elif parameter.ndim != 2 or id(parameter) in output_parameter_ids:
                groups["adamw_decay"].append((name, parameter))
            else:
                groups["muon"].append((name, parameter))

    _validate_param_groups(model, groups, output_parameter_ids)
    return groups


def _validate_param_groups(
    model: nn.Module, groups: ParamGroups, output_parameter_ids: set[int]
) -> None:
    """Verify that every trainable parameter is classified exactly once.

    Args:
        model: Model to optimize.
        groups: Classified parameters.
        output_parameter_ids: Ids of the output layers' parameters.
    """
    expected = {
        id(parameter): name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    occurrences: dict[int, list[str]] = {}
    for entries in groups.values():
        for name, parameter in entries:
            occurrences.setdefault(id(parameter), []).append(name)

    missing = [
        name for identifier, name in expected.items() if identifier not in occurrences
    ]
    duplicated = [names for names in occurrences.values() if len(names) != 1]
    unexpected = [
        names[0]
        for identifier, names in occurrences.items()
        if identifier not in expected
    ]
    foreign_output_parameters = output_parameter_ids.difference(expected)
    if missing or duplicated or unexpected or foreign_output_parameters:
        raise ValueError(
            "Invalid optimizer parameter classification: "
            f"missing={missing}, duplicated={duplicated}, unexpected={unexpected}, "
            f"foreign_output_parameters={len(foreign_output_parameters)}"
        )

    invalid_muon = [name for name, parameter in groups["muon"] if parameter.ndim != 2]
    if invalid_muon:
        raise ValueError(f"Muon parameters must be 2-D: {invalid_muon}")


def newton_schulz(
    matrices: torch.Tensor, epsilon: float | torch.Tensor = 1e-7
) -> torch.Tensor:
    """Orthogonalize matrices with the quintic Newton-Schulz iteration in bfloat16.

    Args:
        matrices: A matrix or a stack of matrices.
        epsilon: Lower bound of the norm.

    Returns:
        The orthogonalized matrices.
    """
    a, b, c = NS_COEFFICIENTS
    orthogonal = matrices.bfloat16().reshape(-1, *matrices.shape[-2:])
    transposed = orthogonal.shape[-2] > orthogonal.shape[-1]
    if transposed:
        orthogonal = orthogonal.mT
    norm = torch.linalg.vector_norm(orthogonal, dim=(-2, -1), keepdim=True)
    orthogonal = orthogonal / norm.clamp_min(float(epsilon))
    for _ in range(NS_STEPS):
        gram = orthogonal @ orthogonal.mT
        gram_update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        orthogonal = torch.baddbmm(orthogonal, gram_update, orthogonal, beta=a)
    if transposed:
        orthogonal = orthogonal.mT
    return orthogonal.reshape(matrices.shape).contiguous()


MUON_ORTHOGONALIZATIONS = {
    "newton_schulz": {"use_polar_express": False, "newton_schulz_func": newton_schulz},
    "dion_newton_schulz": {"use_polar_express": False, "newton_schulz_func": None},
    "polar_express": {"use_polar_express": True, "newton_schulz_func": None},
}


def _param_group(
    entries: list[ParamEntry], algorithm: str, weight_decay: float, epsilon: float
) -> dict:
    """Create one Dion parameter group.

    Args:
        entries: Classified parameters.
        algorithm: "muon" or "adamw".
        weight_decay: Weight decay.
        epsilon: Epsilon of the algorithm.

    Returns:
        The parameter group.
    """
    return {
        "params": [parameter for _, parameter in entries],
        "algorithm": algorithm,
        "weight_decay": weight_decay,
        "epsilon": epsilon,
    }


def build_optimizer(
    model: nn.Module,
    output_layers: Sequence[nn.Module],
    learning_rate: float,
    weight_decay: float,
    muon_momentum: float = 0.95,
    muon_nesterov: bool = True,
    muon_orthogonalization: str = "newton_schulz",
    muon_eps: float = 1e-7,
    adamw_betas: tuple[float, float] = (0.9, 0.999),
    adamw_eps: float = 1e-8,
    cuda_graph: bool = False,
    verbose: bool = False,
) -> torch.optim.Optimizer:
    """Build one Dion Muon optimizer.

    Muon updates the hidden matrices, AdamW the output layers and scalars.

    Args:
        model: Model to optimize.
        output_layers: Layers optimized with AdamW instead of Muon.
        learning_rate: Learning rate.
        weight_decay: Weight decay.
        muon_momentum: Muon momentum.
        muon_nesterov: Whether Muon uses Nesterov momentum.
        muon_orthogonalization: A key of `MUON_ORTHOGONALIZATIONS`.
        muon_eps: Muon epsilon.
        adamw_betas: AdamW betas.
        adamw_eps: AdamW epsilon.
        cuda_graph: Whether to replay the step as a CUDA graph.
        verbose: Whether to print the parameter groups.

    Returns:
        The optimizer.
    """
    if muon_orthogonalization not in MUON_ORTHOGONALIZATIONS:
        raise ValueError(
            f"unknown muon_orthogonalization {muon_orthogonalization!r}, "
            f"expected one of {tuple(MUON_ORTHOGONALIZATIONS)}"
        )
    groups = classify_params(model, output_layers)
    shapes = {tuple(parameter.shape) for _, parameter in groups["muon"]}
    torch._dynamo.config.recompile_limit += len(shapes)
    optimizer = Muon(
        [
            _param_group(groups["muon"], "muon", weight_decay, muon_eps),
            _param_group(groups["adamw_decay"], "adamw", weight_decay, adamw_eps),
            _param_group(groups["adamw_no_decay"], "adamw", 0.0, adamw_eps),
        ],
        lr=learning_rate,
        mu=muon_momentum,
        betas=(adamw_betas[0], adamw_betas[1]),
        nesterov=muon_nesterov,
        adjust_lr="rms_norm",
        **MUON_ORTHOGONALIZATIONS[muon_orthogonalization],
    )

    if verbose:
        labels = ("Muon", "AdamW decay", "AdamW no-decay")
        for label, group in zip(labels, optimizer.param_groups, strict=True):
            num_params = sum(parameter.numel() for parameter in group["params"])
            print(
                f"Optimizer [{label}]: lr={group['lr']:g}, "
                f"weight_decay={group['weight_decay']:g}, "
                f"{len(group['params'])} tensors, {num_params} params"
            )

    return CudaGraphOptimizer(optimizer) if cuda_graph else optimizer

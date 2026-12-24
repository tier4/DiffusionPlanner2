"""Dion Muon for hidden matrices with AdamW parameter groups for the rest."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Generator, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
from dion import Muon
from dion.cuda_graph import CudaGraphOptimizer
from dion.megabatch_base import adjust_lr_rms_norm
from dion.muon import muon_update_post_orthogonalize, muon_update_pre_orthogonalize
from dion.opt_utils import AsyncTask

ParamEntry = tuple[str, nn.Parameter]
ParamGroups = dict[str, list[ParamEntry]]

# Coefficients of the quintic Newton-Schulz iteration, from Keller Jordan's Muon.
NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
NS_STEPS = 5

# GPU time to launch the operations for one stack of equal shapes, however small, in the unit of
# `balanced_shares` (short side squared times the sum of the sides): 45 us, as four 384 x 384 matrices take.
STACK_WORK = 4 * 384**2 * 768

# Affine normalization parameters and lookup tables are optimized without decay.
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


def classify_params(
    model: nn.Module, output_layers: Sequence[nn.Module]
) -> ParamGroups:
    """Classify trainable parameters into Muon and AdamW groups."""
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
    """Verify that every trainable parameter is classified exactly once."""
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
    """Orthogonalize a matrix or a stack of matrices with the quintic Newton-Schulz iteration in bfloat16."""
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


def balanced_shares(shapes: Sequence[torch.Size], ranks: int) -> list[list[int]]:
    """Indices of the matrices each rank orthogonalizes: the matrices in order of shape, cut into runs whose longest GPU time is as short as possible."""
    order = sorted(range(len(shapes)), key=lambda i: tuple(shapes[i]))
    work = [min(shape) ** 2 * sum(shape) for shape in shapes]

    def fill(limit: int) -> list[list[int]]:
        """Runs of at most `limit` work each."""
        shares: list[list[int]] = [[]]
        load = 0
        for index in order:
            same = bool(shares[-1]) and shapes[shares[-1][-1]] == shapes[index]
            load += work[index] + (0 if same else STACK_WORK)
            if load > limit and shares[-1]:
                shares.append([])
                load = work[index] + STACK_WORK
            shares[-1].append(index)
        return shares

    low, high = max(work), sum(work) + len(work) * STACK_WORK
    while low < high:
        middle = (low + high) // 2
        if len(fill(middle)) <= ranks:
            high = middle
        else:
            low = middle + 1
    shares = fill(high)
    return shares + [[] for _ in range(ranks - len(shares))]


class BalancedMuon(Muon):
    """Dion's Muon with the orthogonalizations shared evenly between the data-parallel ranks and exchanged once per step, where Dion splits and exchanges every matrix shape on its own."""

    def _create_ortho_tasks(
        self, param_groups: list[dict]
    ) -> Generator[AsyncTask, None, None]:
        for group in param_groups:
            yield AsyncTask(self._update(group))

    def _update(self, group: dict) -> Generator[None, None, None]:
        """One Muon step of a parameter group, with Dion's momentum and weight updates."""
        params = [p for p in group["params"] if p.grad is not None]
        by_shape = defaultdict(list)
        for index, parameter in enumerate(params):
            by_shape[parameter.shape].append(index)

        updates: list[torch.Tensor] = [torch.empty(0)] * len(params)
        for indices in by_shape.values():
            inputs = muon_update_pre_orthogonalize(
                G=[params[i].grad for i in indices],
                M=[
                    self._get_or_initialize_state(params[i], "muon", group)["momentum"]
                    for i in indices
                ],
                momentum=torch.tensor(group["mu"]),
                nesterov=group["nesterov"],
            )
            for index, value in zip(indices, inputs, strict=True):
                updates[index] = value

        shares = balanced_shares([p.shape for p in params], self._world_size)
        width = max(sum(params[i].numel() for i in share) for share in shares)
        mine = torch.zeros(width, dtype=torch.bfloat16, device=params[0].device)
        offset = 0
        for indices in _runs_of_equal_shape(shares[self._device_rank], params):
            matrices = torch.stack([updates[i] for i in indices])
            orthogonal = self._newton_schulz_func(matrices, epsilon=group["epsilon"])
            mine[offset : offset + matrices.numel()] = orthogonal.reshape(-1)
            offset += matrices.numel()

        exchanged = mine
        if self._process_group is not None:
            exchanged = mine.new_empty(width * self._world_size)
            work = dist.all_gather_into_tensor(
                exchanged, mine, group=self._process_group, async_op=True
            )
            yield
            assert work is not None
            work.wait()
        for rank, share in enumerate(shares):
            offset = rank * width
            for i in share:
                end = offset + params[i].numel()
                updates[i] = exchanged[offset:end].view(params[i].shape)
                offset = end

        for shape, indices in by_shape.items():
            muon_update_post_orthogonalize(
                X=[params[i] for i in indices],
                U=[updates[i] for i in indices],
                base_lr=group["lr"],
                adjusted_lr=adjust_lr_rms_norm(group["lr"], shape, flatten=False),
                weight_decay=torch.tensor(group["weight_decay"]),
            )


def _runs_of_equal_shape(
    share: list[int], params: list[nn.Parameter]
) -> list[list[int]]:
    """Split a rank's share, sorted by shape, into its groups of one shape."""
    runs: list[list[int]] = []
    for index in share:
        if runs and params[runs[-1][0]].shape == params[index].shape:
            runs[-1].append(index)
        else:
            runs.append([index])
    return runs


def _param_group(
    entries: list[ParamEntry], algorithm: str, weight_decay: float, epsilon: float
) -> dict:
    """One Dion parameter group over the classified parameters `entries`."""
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
    """Build one Dion Muon optimizer (Muon on hidden matrices, AdamW on output layers and scalars), its step optionally replayed as a CUDA graph. The data-parallel ranks share the orthogonalizations."""
    if muon_orthogonalization not in MUON_ORTHOGONALIZATIONS:
        raise ValueError(
            f"unknown muon_orthogonalization {muon_orthogonalization!r}, "
            f"expected one of {tuple(MUON_ORTHOGONALIZATIONS)}"
        )
    groups = classify_params(model, output_layers)
    shapes = {tuple(parameter.shape) for _, parameter in groups["muon"]}
    torch._dynamo.config.recompile_limit += len(shapes)
    optimizer = BalancedMuon(
        [
            _param_group(groups["muon"], "muon", weight_decay, muon_eps),
            _param_group(groups["adamw_decay"], "adamw", weight_decay, adamw_eps),
            _param_group(groups["adamw_no_decay"], "adamw", 0.0, adamw_eps),
        ],
        distributed_mesh=dist.group.WORLD if dist.is_initialized() else None,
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

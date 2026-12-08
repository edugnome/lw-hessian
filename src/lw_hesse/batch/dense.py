import torch
import torch.nn as nn
from collections import OrderedDict


def _is_activation_module(mod: nn.Module) -> bool:
    """
    Вспомогательная функция: возвращает True, если у модуля нет параметров
    (обычно это чистая активация: Sigmoid, ReLU, Tanh и т.п.).
    """
    return sum(p.numel() for p in mod.parameters()) == 0


def flatten_grads(grad_list, layer_params):
    """
    Склеиваем список градиентов (по каждому параметру слоя) в один вектор,
    подставляя нули там, где grad = None.
    Возвращает (grads_vector, shapes).
    """
    flat = []
    shapes = []
    for g, p in zip(grad_list, layer_params):
        if g is None:
            flat.append(torch.zeros_like(p).view(-1))
            shapes.append(p.shape)
        else:
            flat.append(g.contiguous().view(-1))
            shapes.append(g.shape)
    return torch.cat(flat), shapes


def compute_hessian_of_scalar_function(scalar_output, layer_params):
    """
    Вычисляет Hessian (вторые производные) размерности (P, P),
    где P = сумма чисел параметров в layer_params.
    Используем построчный вызов grad для каждой компоненты первого градиента.
    """
    # 1) Градиент (Jacobian) scalar_output по параметрам
    grads = torch.autograd.grad(
        scalar_output,
        layer_params,
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )
    grads_vector, _ = flatten_grads(grads, layer_params)
    param_count = grads_vector.numel()

    H = torch.zeros(param_count, param_count, device=grads_vector.device)

    for i in range(param_count):
        if not grads_vector[i].requires_grad:
            # компонента градиента константна => её вторые произв. = 0
            continue
        g2 = torch.autograd.grad(
            grads_vector[i], layer_params, retain_graph=True, allow_unused=True
        )
        g2_vector, _ = flatten_grads(g2, layer_params)
        H[i, :] = g2_vector

    return H


def _flatten_modules(modules):
    for module in modules:
        if isinstance(module, nn.ModuleList):
            yield from _flatten_modules(module)
        else:
            yield module


def chunkify_model_with_activations(model: nn.Module):
    """Pair each parameterized batch layer with the next parameterless module, if any."""
    modules = list(_flatten_modules(model.children()))
    chunks = []
    index = 0
    while index < len(modules):
        layer = modules[index]
        index += 1
        if _is_activation_module(layer):
            continue

        activation = None
        if index < len(modules) and _is_activation_module(modules[index]):
            activation = modules[index]
            index += 1
        chunks.append((layer, activation))
    return chunks


def _forward_chunk(chunk, inputs):
    layer, activation = chunk
    outputs = layer(inputs)
    return activation(outputs) if activation is not None else outputs


def _fixed_inputs(chunks, index, inputs):
    # Evaluate the preceding layers to obtain the fixed input for this layer.
    with torch.no_grad():
        for earlier in chunks[:index]:
            inputs = _forward_chunk(earlier, inputs)
    return inputs.detach().requires_grad_(True)


def compute_local_hessians_for_chunks(
    model: nn.Module, x: torch.Tensor, aggregator=torch.sum
):
    """Return dense local Hessians in layer order. The scalar is a block output, not a loss."""
    chunks = chunkify_model_with_activations(model)
    hessians = OrderedDict()
    for index, chunk in enumerate(chunks):
        parameters = list(chunk[0].parameters())
        if not parameters:
            hessians[index] = torch.zeros(0, 0)
            continue

        inputs = _fixed_inputs(chunks, index, x)
        with torch.enable_grad():
            scalar = aggregator(_forward_chunk(chunk, inputs))
            hessians[index] = compute_hessian_of_scalar_function(
                scalar, parameters
            ).detach()

    return hessians

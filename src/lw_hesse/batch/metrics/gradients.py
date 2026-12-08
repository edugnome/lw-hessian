def extract_gradients_by_layer(model):
    """Copy gradients before the optimizer updates the parameters."""
    grads = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            grads[name] = param.grad.detach().clone()
        else:
            grads[name] = None

    return grads

import torch


def _trainable_params(model):
    return [p for p in model.parameters() if p.requires_grad]


def _flatten_grad(loss, params):
    grads = torch.autograd.grad(
        loss,
        params,
        retain_graph=True,
        allow_unused=True
    )
    flat = []
    for param, grad in zip(params, grads):
        if grad is None:
            flat.append(torch.zeros_like(param, memory_format=torch.preserve_format).reshape(-1))
        else:
            flat.append(grad.detach().reshape(-1))
    return torch.cat(flat)


def _safe_cosine(grad_a, grad_b):
    denom = torch.norm(grad_a) * torch.norm(grad_b)
    if denom.item() <= 1e-12:
        return None
    return (torch.dot(grad_a, grad_b) / (denom + 1e-12)).item()


def _gradient_cosines(model, mse_loss, pde_loss, sym_loss, cross_loss=None):
    params = _trainable_params(model)
    losses = {
        "mse": mse_loss,
        "pde": pde_loss,
        "sym": sym_loss
    }
    if cross_loss is not None:
        losses["cross"] = cross_loss

    grads = {
        name: _flatten_grad(loss, params)
        for name, loss in losses.items()
    }
    cosines = {
        "cos_mse_pde": _safe_cosine(grads["mse"], grads["pde"]),
        "cos_mse_sym": _safe_cosine(grads["mse"], grads["sym"]),
        "cos_pde_sym": _safe_cosine(grads["pde"], grads["sym"])
    }
    if "cross" in grads:
        cosines.update({
            "cos_mse_cross": _safe_cosine(grads["mse"], grads["cross"]),
            "cos_sym_cross": _safe_cosine(grads["sym"], grads["cross"]),
            "cos_pde_cross": _safe_cosine(grads["pde"], grads["cross"])
        })
    return cosines


def _init_cos_stats():
    return {
        "cos_mse_pde": [],
        "cos_mse_sym": [],
        "cos_pde_sym": [],
        "cos_mse_cross": [],
        "cos_sym_cross": [],
        "cos_pde_cross": []
    }


def _append_cos_stats(stats, cosines):
    for key, value in cosines.items():
        if value is not None:
            stats[key].append(value)


def _summarize_cos_stats(stats):
    summary = {}
    for key, values in stats.items():
        if not values:
            summary[key] = float("nan")
            summary[f"{key}_min"] = float("nan")
            summary[f"conflict_{key.replace('cos_', '')}"] = float("nan")
            continue
        tensor = torch.tensor(values, dtype=torch.float32)
        summary[key] = float(tensor.mean().item())
        summary[f"{key}_min"] = float(tensor.min().item())
        summary[f"conflict_{key.replace('cos_', '')}"] = float((tensor < 0).float().mean().item())
    return summary


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    loss_weighter,
    criterion,
    device,
    use_pcgrad=True,
    log_gradient_cosine=False,
    grad_cosine_batches=1
):
    model.train()
    total_loss, total_mse = 0.0, 0.0
    total_pde1, total_pde2, total_sym, total_cross = 0.0, 0.0, 0.0, 0.0
    cos_stats = _init_cos_stats()
    grad_cosine_batches = max(0, int(grad_cosine_batches))

    for batch_idx, (inputs, targets, id_iq_now, id_iq_next, we) in enumerate(dataloader):
        inputs, targets = inputs.to(device), targets.to(device)
        id_iq_now, id_iq_next = id_iq_now.to(device), id_iq_next.to(device)
        we = we.to(device)

        optimizer.zero_grad()

        # [Modification]: ANN and SCN do not use physical loss functions; they rely purely on MSE backpropagation.
        if model.mode in ["ANN", "SCN"]:
            flux_pred = model(inputs, id_iq_now, id_iq_next, we)
            loss = criterion(flux_pred, targets)
            mse_val = loss.item()
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        # PINN enables physical losses. PCGrad can be switched off for ablation studies.
        elif model.mode == "PINN":
            flux_pred, loss_pde1, loss_pde2, loss_sym, loss_cross = model(inputs, id_iq_now, id_iq_next, we)
            mse_loss = criterion(flux_pred, targets)
            mse_val = mse_loss.item()
            loss_pde = loss_pde1 + loss_pde2

            if log_gradient_cosine and batch_idx < grad_cosine_batches:
                cosines = _gradient_cosines(model, mse_loss, loss_pde, loss_sym, loss_cross)
                _append_cos_stats(cos_stats, cosines)
            
            weighted_losses = loss_weighter([mse_loss, loss_pde1, loss_pde2, loss_sym, loss_cross])
            
            total_pde1 += loss_pde1.item()
            total_pde2 += loss_pde2.item()
            total_sym += loss_sym.item()
            total_cross += loss_cross.item()

            if use_pcgrad and hasattr(optimizer, "pc_backward"):
                optimizer.pc_backward(weighted_losses)
                total_weighted_loss = torch.stack(weighted_losses).sum()
            else:
                total_weighted_loss = torch.stack(weighted_losses).sum()
                total_weighted_loss.backward()
            optimizer.step()
            
            total_loss += total_weighted_loss.item()

        total_mse += mse_val

    avg_total_loss = total_loss / len(dataloader)
    avg_mse_loss = total_mse / len(dataloader)

    weights_dict = {}
    if model.mode == "PINN" and loss_weighter is not None:
        avg_pde1 = total_pde1 / len(dataloader)
        avg_pde2 = total_pde2 / len(dataloader)
        avg_sym = total_sym / len(dataloader)
        avg_cross = total_cross / len(dataloader)
        
        with torch.no_grad():
            ws = loss_weighter.get_weights() 
            weights_dict = {
                'w_mse': float(ws[0]),
                'w_pde1': float(ws[1]),
                'w_pde2': float(ws[2]),
                'w_sym': float(ws[3]),
                'w_cross': float(ws[4]),
                'loss_mse': avg_mse_loss,
                'loss_pde1': avg_pde1,
                'loss_pde2': avg_pde2,
                'loss_sym': avg_sym,
                'loss_cross': avg_cross
            }
            weights_dict.update(_summarize_cos_stats(cos_stats))

    return avg_total_loss, avg_mse_loss, weights_dict


def validate(model, dataloader, criterion, device):
    """Validation function"""
    model.eval()
    total_mse = 0.0
    with torch.no_grad():
        for inputs, targets, id_iq_now, id_iq_next, we in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            id_iq_now = id_iq_now.to(device)
            we = we.to(device)
            
            if model.mode in ["PINN", "SCN"]:
                flux_pred = model.forward_flux(id_iq_now)
            else: # ANN
                flux_pred = model.forward_flux(id_iq_now)
                
            loss = criterion(flux_pred, targets)
            total_mse += loss.item()
            
    return total_mse / len(dataloader)

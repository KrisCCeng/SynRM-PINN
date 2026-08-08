import os
import argparse
import re
import yaml
import time
import torch
import torch.nn as nn
import torch.optim as optim
from src import (
    MotorDataset, 
    create_dataloader, 
    SymmetricSynRMModel, 
    TraditionalANN,
    PCGrad, 
    StaticLossWeights,
    train_one_epoch
)
from src.utils import set_seed, ExperimentLogger, get_device


def _float_token(value):
    return f"{float(value):g}".replace("-", "m").replace(".", "p")


def main(args):
    # --- 1. Parameter and path setup ---
    config = {}
    if args.config:
        config_path = args.config
        if not os.path.exists(config_path) and not config_path.startswith('configs'):
            config_path = os.path.join('configs', args.config)
            
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"[Error] Configuration file not found: '{args.config}' or '{config_path}'!")
            
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f) or {}
        print(f"[Config] Successfully loaded configuration file: {config_path}")
            
    mode = args.mode if args.mode is not None else config.get('mode', "SCN")
    seed = config.get('seed', 42)
    
    data_cfg = config.get('data', {})
    data_dir = args.data_dir if args.data_dir is not None else data_cfg.get('data_dir')
    batch_size = args.batch_size if args.batch_size is not None else data_cfg.get('batch_size', 512)
    i_norm = data_cfg.get('i_norm', 4.0)
    psi_norm = data_cfg.get('psi_norm', 1.5)
    
    train_cfg = config.get('training', {})
    epochs = args.epochs if args.epochs is not None else train_cfg.get('epochs', 1000)
    lr = float(args.lr if args.lr is not None else train_cfg.get('lr', 1e-2))
    dt = float(args.dt if args.dt is not None else train_cfg.get('dt', 1e-4))
    hidden_dim = args.hidden_dim if args.hidden_dim is not None else train_cfg.get('hidden_dim', [64, 64])
    w_mse = float(args.w_mse if args.w_mse is not None else train_cfg.get('w_mse', 1.0))
    legacy_w_phys = args.w_phys if args.w_phys is not None else train_cfg.get('w_phys', 0.25)
    w_sym = float(args.w_sym if args.w_sym is not None else train_cfg.get('w_sym', legacy_w_phys))
    raw_w_pde = float(args.w_pde if args.w_pde is not None else train_cfg.get('w_pde', 0.0))
    use_pde_loss = args.use_pde_loss if args.use_pde_loss is not None else train_cfg.get('use_pde_loss', raw_w_pde != 0.0)
    use_pde_loss = bool(use_pde_loss)
    w_pde = raw_w_pde if use_pde_loss else 0.0
    raw_w_cross = float(args.w_cross if args.w_cross is not None else train_cfg.get('w_cross', 0.0))
    use_cross_loss = args.use_cross_loss if args.use_cross_loss is not None else train_cfg.get('use_cross_loss', raw_w_cross != 0.0)
    use_cross_loss = bool(use_cross_loss)
    w_cross = raw_w_cross if use_cross_loss else 0.0
    legacy_use_pcgrad = args.use_pcgrad if args.use_pcgrad is not None else train_cfg.get('use_pcgrad', True)
    requested_pcgrad_mode = args.pcgrad_mode if args.pcgrad_mode is not None else train_cfg.get('pcgrad_mode')
    if requested_pcgrad_mode is None:
        pcgrad_mode = "pairwise" if bool(legacy_use_pcgrad) else "off"
    else:
        pcgrad_mode = str(requested_pcgrad_mode).lower()
        if pcgrad_mode not in {"pairwise", "mse_anchor", "off"}:
            raise ValueError("training.pcgrad_mode must be one of: pairwise, mse_anchor, off.")
    use_pcgrad = pcgrad_mode != "off"
    log_gradient_cosine = args.log_gradient_cosine if args.log_gradient_cosine is not None else train_cfg.get('log_gradient_cosine', mode == "PINN")
    log_gradient_cosine = bool(log_gradient_cosine)
    grad_cosine_batches = args.grad_cosine_batches if args.grad_cosine_batches is not None else train_cfg.get('grad_cosine_batches', 1)
    grad_cosine_batches = int(grad_cosine_batches)
    raw_early_stop_lr = args.early_stop_lr if args.early_stop_lr is not None else train_cfg.get('early_stop_lr')
    early_stop_lr = None if raw_early_stop_lr in (None, 0, "0") else float(raw_early_stop_lr)

    output_cfg = config.get('output', {})
    output_dir = args.output_dir if args.output_dir is not None else output_cfg.get('dir')
    model_id = args.model_id if args.model_id is not None else output_cfg.get('model_id')
    if model_id is not None:
        model_id = str(model_id)
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", model_id):
            raise ValueError("output.model_id may only contain letters, numbers, '_', '-', and '.'.")
    
    # Uniformly convert to list for passing, and generate string for naming
    if isinstance(hidden_dim, int):
        hidden_dim = [hidden_dim, hidden_dim]
    hidden_str = "_".join(map(str, hidden_dim)) # For example "64_32"
    
    if data_dir is None:
        raise ValueError("Must specify data_dir via command line --data_dir or in the yaml file under data!")
        
    dataset_name = os.path.basename(os.path.normpath(data_dir))
    
    output_base = output_dir or os.path.join("outputs", dataset_name)
    save_dir = os.path.join(output_base, "models")
    log_dir = os.path.join(output_base, "logs")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    set_seed(seed)
    device = get_device()
    
    # --- 2. Data Loading ---
    folder_list = data_cfg.get('folders', ["d_axis", "q_axis", "cross"])
    train_folders = [os.path.join(data_dir, f) for f in folder_list]
    
    print(f"[{dataset_name}] Loading data from: {train_folders}")
    train_loader = create_dataloader(train_folders, batch_size=batch_size, shuffle=True)

    # --- 3. Model Initialization ---
    if mode == "ANN":
        print("[Model] Initializing Traditional Black-box ANN...")
        model = TraditionalANN(
            i_norm=i_norm, 
            psi_norm=psi_norm,
            hidden_dim=hidden_dim
        ).to(device)
    else:
        print(f"[Model] Initializing Structure-Constrained Model (Mode: {mode})...")
        model = SymmetricSynRMModel(
            dt=dt, 
            mode=mode,
            i_norm=i_norm, 
            psi_norm=psi_norm,
            hidden_dim=hidden_dim
        ).to(device)
        model.compute_cross_loss = use_cross_loss
    
    # Loss weight control
    if mode == "PINN":
        loss_weighter = StaticLossWeights(w_mse=w_mse, w_pde=w_pde, w_sym=w_sym, w_cross=w_cross).to(device)
        params = model.parameters() 
        weight_str = (
            f"_MSE{_float_token(w_mse)}"
            f"_PDE{_float_token(w_pde)}"
            f"_R{_float_token(w_sym)}"
        )
        if use_cross_loss:
            weight_str += f"_CROSS{_float_token(w_cross)}"
        pcgrad_token = {"pairwise": "1", "mse_anchor": "MSEAnchor", "off": "0"}[pcgrad_mode]
        weight_str += f"_PCGrad{pcgrad_token}"
    else:
        loss_weighter = None
        params = model.parameters()
        use_pcgrad = False
        pcgrad_mode = "off"
        use_pde_loss = False
        use_cross_loss = False
        weight_str = "" # ANN and SCN do not have physical weights, no suffix needed

    # Create native Adam optimizer
    base_optimizer = optim.Adam(params, lr=lr)
    
    if mode == "PINN" and use_pcgrad:
        optimizer = PCGrad(base_optimizer, mode=pcgrad_mode)
        scheduler_optim = base_optimizer
    else:
        optimizer = base_optimizer
        scheduler_optim = base_optimizer

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(scheduler_optim, mode='min', factor=0.5, patience=20)
    criterion = nn.MSELoss()
    
    # [Modification]: Add weight_str to log and model naming
    default_run_name = f"{mode}_Net{hidden_str}_Bz{batch_size}_Ep{epochs}{weight_str}"
    run_name = model_id or default_run_name
    log_save_name = f"{run_name}.csv"
    logger = ExperimentLogger(save_dir=log_dir, filename=log_save_name)

    # --- 4. Training and Saving ---
    # Filename includes underscore-concatenated layer sizes, along with the weight suffix
    model_save_name = f"{run_name}.pth"
    model_save_path = os.path.join(save_dir, model_save_name)
    
    print(f"Start training... Model will be saved as {model_save_name}")
    if mode == "PINN":
        print(
            f"[Loss Config] w_mse={w_mse:g}, w_pde={w_pde:g}, "
            f"w_sym={w_sym:g}, w_cross={w_cross:g}, "
            f"use_pde_loss={use_pde_loss}, use_cross_loss={use_cross_loss}, "
            f"use_pcgrad={use_pcgrad}, pcgrad_mode={pcgrad_mode}"
        )
        print(
            f"[Grad Cosine] enabled={log_gradient_cosine}, "
            f"batches_per_epoch={max(0, grad_cosine_batches)}"
        )
        if early_stop_lr is not None:
            print(f"[Early Stop] enabled=True, stop when lr <= {early_stop_lr:g}")
    best_loss = float('inf')

    start_time = time.time() # Record training start time
    
    for epoch in range(1, epochs + 1):
        avg_loss, avg_mse, weights = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_weighter,
            criterion,
            device,
            use_pcgrad=use_pcgrad,
            log_gradient_cosine=log_gradient_cosine,
            grad_cosine_batches=grad_cosine_batches
        )
        scheduler.step(avg_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        log_data = {
            'train_loss': avg_loss,
            'mse_loss': avg_mse,
            'lr': current_lr
        }
        if weights:
            log_data.update(weights)
        
        logger.log_metrics(epoch, log_data)
        
        # Save the best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), model_save_path)
            
        if epoch % 10 == 0:
            log_str = f"Ep {epoch} | Loss: {avg_loss:.5f} | MSE: {avg_mse:.5f} | LR: {current_lr:.1e}"
            if mode == "PINN" and weights:
                # Print weights and corresponding raw PDE1 loss for intuitive monitoring
                log_str += (
                    f" | w_PDE1: {weights.get('w_pde1', 0):.4g}"
                    f" | w_Sym: {weights.get('w_sym', 0):.4g}"
                    f" | w_Cross: {weights.get('w_cross', 0):.4g}"
                    f" | raw_PDE1: {weights.get('loss_pde1', 0):.5f}"
                )
                if 'cos_mse_sym' in weights:
                    log_str += (
                        f" | cos_MSE_R: {weights.get('cos_mse_sym', 0):.3f}"
                        f" | conf_MSE_R: {weights.get('conflict_mse_sym', 0):.2f}"
                    )
            print(log_str)

        if early_stop_lr is not None and current_lr <= early_stop_lr:
            print(f"[Early Stop] lr={current_lr:.3e} <= {early_stop_lr:.3e} at epoch {epoch}.")
            break

    total_time = time.time() - start_time # Calculate total time
    logger.save()
    print(f"Training finished in {total_time:.2f} seconds. Best Loss: {best_loss:.6f}")

    if os.path.exists(model_save_path):
        best_state = torch.load(model_save_path)
        torch.save({
            'state_dict': best_state,
            'train_time': total_time,
            'metadata': {
                'model_id': run_name,
                'mode': mode,
                'seed': int(seed),
                'hidden_dim': list(hidden_dim),
                'batch_size': int(batch_size),
                'max_epochs': int(epochs),
                'stop_epoch': int(epoch),
                'early_stop_lr': early_stop_lr,
                'learning_rate': float(lr),
                'dt': float(dt),
                'i_norm': float(i_norm),
                'psi_norm': float(psi_norm),
                'w_mse': float(w_mse),
                'w_pde': float(w_pde),
                'w_sym': float(w_sym),
                'w_cross': float(w_cross),
                'use_pde_loss': bool(use_pde_loss),
                'use_cross_loss': bool(use_cross_loss),
                'use_pcgrad': bool(use_pcgrad),
                'pcgrad_mode': pcgrad_mode,
                'best_train_loss': float(best_loss),
                'data_dir': os.path.normpath(data_dir),
            }
        }, model_save_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default=None, help="Data main directory path (e.g., data/simulation/sim1)")
    parser.add_argument("--output_dir", type=str, default=None, help="Exact output directory containing models/ and logs/")
    parser.add_argument("--model_id", type=str, default=None, help="Short unique model/log identifier")
    parser.add_argument("--mode", type=str, default=None, choices=["ANN", "SCN", "PINN"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--hidden_dim", type=int, default=None, help="Network hidden layer dimensions")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--dt", type=float, default=None)
    parser.add_argument("--w_mse", type=float, default=None, help="Weight of the PINN data-fitting MSE loss")
    parser.add_argument("--w_pde", type=float, default=None, help="Shared weight of PDE1/PDE2 residual losses")
    parser.add_argument("--w_sym", type=float, default=None, help="Weight of Maxwell reciprocity/symmetry loss")
    parser.add_argument("--w_cross", type=float, default=None, help="Weight of cross-saturation monotonicity loss")
    parser.add_argument("--w_phys", type=float, default=None, help="Legacy alias for --w_sym")
    parser.add_argument("--use_pcgrad", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--pcgrad_mode", type=str, default=None, choices=["pairwise", "mse_anchor", "off"])
    parser.add_argument("--use_pde_loss", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--use_cross_loss", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--log_gradient_cosine", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--grad_cosine_batches", type=int, default=None, help="Number of batches per epoch used for gradient cosine logging")
    parser.add_argument("--early_stop_lr", type=float, default=None, help="Stop training once scheduler reduces lr to this value or below")
    args = parser.parse_args()
    main(args)

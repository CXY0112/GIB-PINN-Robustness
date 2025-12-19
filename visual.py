import tool
import numpy as np
import torch
import config

if config.dim==2:
    save_path = f"./result/{config.Equation_type}_2d/pred_val.npz"
elif config.dim ==1:
    save_path = f"./result/{config.Equation_type}/pred_val.npy"

soure_save_path = config.data_path

if config.dim == 2:
    with np.load(save_path, allow_pickle=True) as data:
        values = data['solution']    
        t = data['t_eval']
        metadata = data['parameters'].item() 
        print("Complete data:",data['solution'].shape)
        print("Data shape:", values.shape)
        print("Parameter info:", metadata)

        # Extract Lx and Ly from metadata
        Lx_val = metadata.get('Lx', 5.0) # Use .get() for safety
        Ly_val = metadata.get('Ly', 5.0)
                
        tool.visual_2D(values, t, Lx=Lx_val, Ly=Ly_val, interval=0.05,vmin=-1,vmax=1)
    print("\n--- Starting MSE Calculation ---")
    with np.load(soure_save_path, allow_pickle=True) as src_data:
        gt_values = src_data['solution']
        print(f"Ground truth data shape: {gt_values.shape}")

        # Check if shapes match
        if values.shape != gt_values.shape:
            print(f"Warning: Predicted shape {values.shape} does not match ground truth shape {gt_values.shape}, which may lead to calculation errors or broadcasting issues.")
            # If alignment is needed, slicing can be added here, e.g., gt_values = gt_values[:values.shape[0], ...]

        # --- Method A: Using NumPy for calculation (recommended for pure numerical evaluation) ---
        mse_numpy = np.mean((values - gt_values) ** 2)
        print(f"MSE Loss (NumPy): {mse_numpy:.6e}")

elif config.dim ==1:
    tool.visual_1D(save_path)
    # tool.visual_1D(soure_save_path)
    if soure_save_path.endswith('.npy'):
        src_data = np.load(soure_save_path)                  
    elif soure_save_path.endswith('.npz'):
        src_data = np.load(soure_save_path)['solution']
    if save_path.endswith('.npy'):
        pre_data = np.load(save_path)                 
    elif save_path.endswith('.npz'):
        pre_data = np.load(save_path)['solution']
    # Check if shapes match
    print(f"Ground truth data shape: {src_data.shape}")
    print(f"Predicted data shape: {pre_data.shape}")
    if src_data.shape != pre_data.shape:
        print(f"Warning: Predicted shape {pre_data.shape} does not match ground truth shape {src_data.shape}, which may lead to calculation errors or broadcasting issues.")

        # --- Method A: Using NumPy for calculation ---
    mse_numpy = np.mean((src_data - pre_data) ** 2)
    print(f"MSE Loss (NumPy): {mse_numpy:.6e}")
        
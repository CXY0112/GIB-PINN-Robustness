import torch
import matplotlib.pyplot as plt
import numpy as np
import tool
import model
import config

# Setup
dim = config.dim
path = config.data_path
if dim == 1:
    if path.endswith('.npy'):
        val = np.load(path) 
    elif path.endswith('.npz'):
        npz = np.load(path)
        key = list(npz.files)[0]
        val = npz[key]
    Nx, Nt = val.shape
elif dim == 2:
    data = np.load(path, allow_pickle=True)
    metadata=data['parameters'].item()
    Nx = metadata['Nx']
    Ny = metadata['Ny']
    Nt = metadata['Nt'] +1
    Lx = metadata['Lx']
    Ly = metadata['Ly']

print(f"Nt:{Nt}, Nx:{Nx}")

Struct_num = 2
total_epochs=1000 # train
# total_epochs = 500   # test
lr =0.08
if dim == 1:
    data = tool.build_1D_feat(Nx, Nt, config.initial)  
    # model = model.phyGAT(node_feat_dim=3, hidden_dim=50, output_dim=1 , Struct_num=Struct_num)
    model = model.GN(3, 1, 1, 50, 'add')
elif dim == 2:
    data = tool.build_2D_feat(Nx, Ny, Nt, config.initial)
    # model = model.phyGAT(node_feat_dim=4, hidden_dim=50, output_dim=1 , Struct_num=Struct_num)
    model = model.GN(4,config.msg_dim,config.out_dim,50,'add')

loss_params = {
    's_pde': model.s_pde,
    's_bc': model.s_bc,
    's_ic': model.s_ic
}
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_epochs, 0.002)
from tqdm import tqdm

def train_step(loss):
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    return loss.item()

# Training
losses = []


loop_range = tqdm(range(total_epochs), desc="Training", unit="epoch")

if dim == 1:
    for epoch_idx in loop_range:  
        loss = tool.selfadapt_compute_1D_loss(model, data, Nt=Nt, Nx=Nx, loss_params=loss_params)
        current_loss = train_step(loss)
        losses.append(current_loss)
        
        scheduler.step()

        loop_range.set_postfix(loss=current_loss, lr=scheduler.get_last_lr()[0])

elif dim == 2:
    for epoch_idx in loop_range:
        loss = tool.selfadapt_compute_2D_loss(model, data, Nt=Nt, Nx=Nx, Ny=Ny, loss_params=loss_params)
        current_loss = train_step(loss)
        losses.append(current_loss)
        
        scheduler.step()

        loop_range.set_postfix(loss=current_loss, lr=scheduler.get_last_lr()[0])

        # print(f"Epoch {epoch}, Loss: {current_loss}, LR: {scheduler.get_last_lr()[0]:.6f}")

# Visualization of Training Curves
if dim ==2:
    np.savetxt(f"./result/{config.Equation_type}_2d/losses.txt", losses)
elif dim == 1:
    np.savetxt(f"./result/{config.Equation_type}/losses.txt", losses)
losses = losses[200:]
plt.plot(range(len(losses)), losses)
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training Loss Curve')
plt.grid(True)
plt.show()

# Visualization of Saved or Predicted Values
if dim == 1 :
    u_pred = model(data)
    u_pred = u_pred.view(Nt,Nx)  
    u_pred = torch.flip(torch.transpose(u_pred, 0, 1), dims=[0])
    u_pred = u_pred.detach().numpy()
    u_pred = u_pred[::-1, :]
    pred_val = u_pred
    np.save(f"./result/{config.Equation_type}/pred_val.npy", pred_val)
    tool.visual_1D(f"./result/{config.Equation_type}/pred_val.npy")
elif dim == 2:
    # ==================== Model prediction ====================
    u_pred = model(data).squeeze()                  # [Total nodes] → (Nt * Ny * Nx)
    u_pred = u_pred.view(Nt, Ny, Nx)                # reshape to (Nt, Ny, Nx)

    # ==================== Extract grid coordinates (for saving) ====================
    x_unique = torch.unique(data.x[:, 0])   # x coordinates [-1, 1]
    y_unique = torch.unique(data.x[:, 1])   # y coordinates [-1, 1]
    t_unique = torch.unique(data.x[:, 2])   # t coordinates [0, 1]

    # Convert to numpy
    x_np = x_unique.cpu().numpy()
    y_np = y_unique.cpu().numpy()
    t_np = t_unique.cpu().numpy()

    # Convert predictions to numpy
    u_solution_pred = u_pred.detach().cpu().numpy()   # (Nt, Ny, Nx)

    # ==================== Construct result dictionary and save ====================
    result = {
        'solution': u_solution_pred,      # (Nt, Ny, Nx)
        'x': x_np,
        'y': y_np,
        't_eval': t_np,
        'parameters': {
            'Equation_type': config.Equation_type,
            'dim': dim,
            'Nt': Nt,
            'Nx': Nx,
            'Ny': Ny,
            'Lx': Lx,
            'Ly': Ly
        }
    }
    save_path = f"./result/{config.Equation_type}_2d/pred_val.npz"
    np.savez(save_path, **result)
    print(f"2D prediction results saved to: {save_path}")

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
        
        tool.visual_2D(values, t, Lx=Lx_val, Ly=Ly_val, interval=0.05,vmin=0,vmax=1)
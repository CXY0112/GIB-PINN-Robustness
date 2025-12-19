import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, ChebConv
from torch_geometric.nn.aggr import SumAggregation, MeanAggregation,MaxAggregation
from torch_geometric.nn import MetaLayer, MessagePassing
from torch.nn import Sequential as Seq, Linear as Lin, ReLU, Tanh
import numpy as np
import config

class phyGAT(nn.Module):
    def __init__(self, node_feat_dim=3, hidden_dim=25, output_dim=1 , Struct_num=1):
        super(phyGAT, self).__init__()
        self.Struct_num = Struct_num
        # Adaptive Parameters
        self.s_pde = torch.nn.Parameter(torch.tensor(0.0))
        self.s_bc  = torch.nn.Parameter(torch.tensor(0.0))
        self.s_ic  = torch.nn.Parameter(torch.tensor(0.0))

        # Store the GNNConv layer
        self.gnn_layers = nn.ModuleList()  
        # Store the nn.Linear layer
        self.linear_layers = nn.ModuleList()  

        self.gnn_layers.append(GATConv(node_feat_dim,hidden_dim,heads=1,concat=False) )
        for _ in range(Struct_num-1):
            self.gnn_layers.append(GATConv(hidden_dim, hidden_dim,heads=1,concat=False) )
        self.linear_layers.append(nn.Linear(hidden_dim, output_dim))

        # Graph neural layer initialization weights ("robust")
        for layer in self.gnn_layers:
            d_in = layer.in_channels
            d_out = layer.out_channels
            if d_in >= d_out:
                matrix = np.eye(d_in, d_out).T  # shape [d_out, d_in]
            else:
                matrix = np.zeros((d_out, d_in))
                for j in range(min(d_out, d_in)):
                    matrix[j, j] = 1
            std = 0.085 / np.sqrt(d_out)
            noise = np.random.normal(0, std, size=(d_out, d_in))
            matrix = matrix + noise
            weight_data = torch.from_numpy(matrix).float()
            
        # Linear layer initialization weights ("robust")
        for layer in self.linear_layers:
            d_in = layer.in_features
            d_out = layer.out_features
            if d_in >= d_out:
                matrix = np.eye(d_in, d_out).T  # [d_out, d_in]
            else:
                matrix = np.zeros((d_out, d_in))
                for j in range(min(d_out, d_in)):
                    matrix[j, j] = 1
            std = 0.085 / np.sqrt(d_out)
            noise = np.random.normal(0, std, size=(d_out, d_in))
            matrix = matrix + noise
            weight_data = torch.from_numpy(matrix).float()
            layer.weight.data.copy_(weight_data)

    def forward(self, data):
            x, edge_index = data.x, data.edge_index
            h = torch.tanh(self.gnn_layers[0](x, edge_index))
            
            for i in range(self.Struct_num -1):
                h =  torch.tanh(self.gnn_layers[i + 1](h, edge_index))
            
            delta_u = self.linear_layers[-1](h)  

            return delta_u

class GN(MessagePassing):
    def __init__(self, n_f, msg_dim, out_dim, hidden=300, aggr='add'):
        super(GN, self).__init__(aggr=None)  
        self.aggr_str = aggr  
        self.p = 3
        self.out_dim=out_dim
        self.s_pde = torch.nn.Parameter(torch.tensor(0.0))
        self.s_bc  = torch.nn.Parameter(torch.tensor(0.0))
        self.s_ic  = torch.nn.Parameter(torch.tensor(0.0))
        # Set the aggregation object based on aggr (avoiding None)
        if aggr == 'power_mean':
            self.aggr_obj = None  
            self.p = config.p  
        elif aggr == 'custom':
            self.aggr_obj = None
        elif aggr == 'add' or 'sum':
            self.aggr_obj = SumAggregation() 
        elif aggr == 'mean':
            self.aggr_obj = MeanAggregation() 
        elif aggr == 'max':
            self.aggr_obj = MaxAggregation()
        else:
            raise ValueError(f"Unsupported aggr: {aggr}. Use 'add', 'mean', or 'power_mean'.")

        # Message Generation Function
        self.msg_fnc = Seq(
            # Input dimension: 2*n_f, because the message function receives the concatenation of features from two nodes
            Lin(2*n_f, hidden),
            ReLU(),
            # Tanh(),
            Lin(hidden, hidden),
            ReLU(),
            # Tanh(),
            Lin(hidden, hidden),
            ReLU(),
            # Tanh(),
            ##(Can turn on or off this layer:)
#             Lin(hidden, hidden), 
#             ReLU(),
            Lin(hidden, msg_dim)
        )
        # Message aggregation function (node update function)
        self.node_fnc = Seq(
            # Because the input is the concatenation of the original node features (n_f dimensions) and the aggregated messages (msg_dim dimensions)
            Lin(msg_dim+n_f, hidden),
            ReLU(),
            # Tanh(),
            Lin(hidden, hidden),
            ReLU(),
            # Tanh(),
            Lin(hidden, hidden),
            ReLU(),
            # Tanh(),
            Lin(hidden, out_dim)
        )

        if aggr == 'custom':
            self.custom_mlp = Seq(
                Lin(msg_dim, hidden),  
                ReLU(),
                Lin(hidden, msg_dim)   
            )
    
    #[docs]
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        
        # propagate calls message(), then aggregates based on aggr, and finally calls update()
        return self.propagate(edge_index, size=(x.size(0), x.size(0)), x=x)
      
    def message(self, x_i, x_j):
        # x_i has shape [n_e, n_f]; x_j has shape [n_e, n_f]
        tmp = torch.cat([x_i, x_j], dim=1)  # tmp has shape [E, 2 * in_channels]
        tmp = tmp.float()
        return self.msg_fnc(tmp)
    
    def aggregate(self, inputs, index, ptr=None, dim_size=None):
        if self.aggr_str == 'power_mean':
            # Custom power-mean (p=1.5), improved sign recovery, prevent NaN
            num_nodes = dim_size or (index.max().item() + 1)
            device = inputs.device
            
            # Step 1: |inputs|^p (prevent NaN: clamp & epsilon)
            abs_inputs = torch.abs(inputs).clamp(min=1e-8)
            powered = abs_inputs.pow(self.p)
            powered = torch.clamp(powered, max=1e6)
            
            # Step 2: signed_powered = sign * |m|^p
            signed_powered = torch.sign(inputs) * powered
            
            # Step 3: scatter sum (supports ptr batching, if ptr is not None, can further segment)
            summed_powered = torch.zeros(num_nodes, inputs.size(1), device=device)
            summed_signed = torch.zeros(num_nodes, inputs.size(1), device=device)
            index_expanded = index.unsqueeze(1).expand_as(inputs)
            summed_powered.scatter_add_(0, index_expanded, powered)
            summed_signed.scatter_add_(0, index_expanded, signed_powered)
            
            # Step 4: count & mean
            count = torch.bincount(index, minlength=num_nodes).to(device).unsqueeze(1).expand_as(summed_powered)
            count = count.clamp(min=1)
            mean_powered = summed_powered / count
            mean_signed_powered = summed_signed / count
            
            # Step 5: amplitude & sign recovery
            amplitude = mean_powered.pow(1 / self.p)
            signs = torch.sign(mean_signed_powered)
            aggr_out = signs * amplitude
            
            return aggr_out
        elif self.aggr_str == 'custom':
            # Initial scatter (using mean as baseline, [N, msg_dim])
            num_nodes = dim_size or (index.max().item() + 1)
            device = inputs.device
            
            # Initial aggregation: mean (can be changed to sum)
            summed = torch.zeros(num_nodes, inputs.size(1), device=device)
            index_expanded = index.unsqueeze(1).expand_as(inputs)
            summed.scatter_add_(0, index_expanded, inputs)
            
            count = torch.bincount(index, minlength=num_nodes).to(device).unsqueeze(1).expand_as(summed)
            count = count.clamp(min=1)
            temp_aggr = summed / count  # [N, msg_dim]
            
            # Through a 2-layer MLP fusion (non-linear enhancement of neighborhood information)
            aggr_out = self.custom_mlp(temp_aggr)
            aggr_out = torch.clamp(aggr_out, -1e3, 1e3)  # Prevent NaN
            
            return aggr_out
        else:
            # fallback built-in aggregation: directly call aggr_obj
            if self.aggr_obj is not None:
                return self.aggr_obj(inputs, index, ptr, dim_size)
            else:
                raise ValueError(f"No valid aggr_obj for {self.aggr_str}")
        
    
    def update(self, aggr_out, x=None):
        # aggr_out has shape [n, msg_dim]
        tmp = torch.cat([x, aggr_out], dim=1)
        tmp = tmp.float()
        residual = self.node_fnc(tmp)
        return residual
        # # Partial residual: only update the last 2 dimensions (x_prev, y_prev), keep others as x
        # index=-1*self.out_dim

        # updated_pos = x[:, index:] + residual
        # return updated_pos

class PINN(nn.Module):
    def __init__(self, input_dim=1, layers=5, hidden_dims=50, output_dim=1, activation='tanh', dropout=0.0):
        super(PINN, self).__init__()
        # self.layers = layers
        self.s_pde = torch.nn.Parameter(torch.tensor(0.0))
        self.s_bc  = torch.nn.Parameter(torch.tensor(0.0))
        self.s_ic  = torch.nn.Parameter(torch.tensor(0.0))

        self.input_layer = nn.Linear(input_dim, hidden_dims)
        self.hidden_layers = nn.ModuleList()
        for i in range(layers - 1):
            self.hidden_layers.append(nn.Linear(hidden_dims, hidden_dims))
        self.output_layer = nn.Linear(hidden_dims, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = {'tanh': torch.tanh, 'relu': torch.relu}[activation]
    
    def forward(self, x):
        x = self.activation(self.input_layer(x))
        x = self.dropout(x)
        for layer in self.hidden_layers:
            x = self.activation(layer(x))
            x = self.dropout(x)
        x = self.output_layer(x)
        return x
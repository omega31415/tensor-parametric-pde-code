import torch.nn as nn
import torch
import numpy as np
from typing import Optional, List, Tuple
import opt_einsum as oe
from quadrature import *

from torch.nn.utils import parameters_to_vector, vector_to_parameters

# ********** Activation functions with Derivative **********
# Redefine activation functions and the corresponding local gradient

# tanh(x)
class TNN_Tanh(nn.Module):
    """Tnn_Tanh"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x)

    @torch.jit.export
    def grad(self, x: torch.Tensor) -> torch.Tensor:
        return 1 - torch.tanh(x) ** 2
        
    @torch.jit.export
    def grad2(self, x: torch.Tensor) -> torch.Tensor:
        return 2*torch.tanh(x)*(torch.tanh(x)**2 - 1)


# sigmoid(x)
class TNN_Sigmoid(nn.Module):
    """TNN_Sigmoid"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x)

    @torch.jit.export
    def grad(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x) * (1 - torch.sigmoid(x))

# sin(x)
class TNN_Sin(nn.Module):
    """TNN_Sin"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)

    @torch.jit.export
    def grad(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cos(x)
        
    @torch.jit.export
    def grad2(self, x: torch.Tensor) -> torch.Tensor:
        return -torch.sin(x)
        
# cos(x)
class TNN_Cos(nn.Module):
    """for TNN_Sin"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cos(x)

    @torch.jit.export
    def grad(self, x: torch.Tensor) -> torch.Tensor:
        return -torch.sin(x)

# ReQU(x)=
#         x^2, x\geq0,
#         0,   x<0.
class TNN_ReQU(nn.Module):
    """docstring for TNN_ReQU"""
    @torch.jit.export
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.relu(x)

    @torch.jit.export
    def grad(self, x: torch.Tensor) -> torch.Tensor:
        return 2 * torch.relu(x)

# ********** Network layers **********
# Linear layer for TNN
class TNN_Linear(nn.Module):
    """
    Applies a batch linear transformation to the incoming data:
        input data: x:[dim, n1, N]
        learnable parameters: W:[dim,n2,n1], b:[dim,n2,1]
        output data: y=Wx+b:[dim,n2,N]
 
    Parameters:
        dim: dimension of TNN
        out_features: n2
        in_features: n1
        bias: if bias needed or not (boolean)
    """
    def __init__(self, dim: int, out_features: int, in_features: int, bias: bool):
        super(TNN_Linear, self).__init__()
        self.dim = dim
        self.out_features = out_features
        self.in_features = in_features
        self.has_bias = bias
 
        self.weight = nn.Parameter(torch.empty((self.dim, self.out_features, self.in_features)))
        if bias:
            self.bias = nn.Parameter(torch.empty((self.dim, self.out_features, 1)))
        else:
            self.register_parameter('bias', None)

    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.bias is None:
            if self.in_features == 1:
                return self.weight*x
            else:
                return torch.bmm(self.weight, x)
        else:
            if self.in_features == 1:
                y = self.weight*x + self.bias
                return y
            else:
                return torch.bmm(self.weight, x) + self.bias
            
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)
    

# Scaling layer for TNN.
class TNN_Scaling(nn.Module):
    """
    Define the scaling parameters.

    size:
        [k,p] for Multi-TNN
        [p] for TNN
    """
    def __init__(self, size: List[int]):
        super(TNN_Scaling, self).__init__()
        self.size = size
        self.alpha = nn.Parameter(torch.empty(self.size))


# ********** TNN architectures **********
# One simple TNN
class NEWTNN(nn.Module):
    """
    Architectures of the simple tensor neural network.
    FNN on each demension has the same size,
    and the input integration points are same in different dinension. 
    TNN values and gradient values at data points are provided.

    Parameters:
        dim: dimension of TNN, number of FNNs
        size: [1, n0, n1, ..., nl, p], size of each FNN
        activation: activation function used in hidden layers
        scaling: whether to use scaling parameters
    """
    
    #layers: nn.ModuleList
    #layers_reversed: nn.ModuleList
    def __init__(self, 
                 dim: int, 
                 size: List[int], 
                 activation, 
                 scaling: bool = True, 
                 initializer: str = 'default'):
        super(NEWTNN, self).__init__()
        self.dim = dim
        self.size = size
        self.p = abs(self.size[-1])

        self.activation = activation()

        self.layers :torch.jit.Attribute[nn.ModuleList, None] = nn.ModuleList()
        #self.layers = torch.jit.Attribute(nn.ModuleList(), nn.ModuleList)
        for i in range(1, len(self.size)):
            bias = True if self.size[i] > 0 else False
            layer = TNN_Linear(self.dim, abs(self.size[i]), abs(self.size[i-1]), bias)
            self.layers.append(layer)

        self.layers_reversed :torch.jit.Attribute[nn.ModuleList, None] = nn.ModuleList()
        #self.layers_reversed = torch.jit.Attribute(nn.ModuleList(), nn.ModuleList)
        for i in range(len(self.layers)-1, -1, -1):
            self.layers_reversed.append(self.layers[i])

        #self.scaling_layer: Optional[TNN_Scaling]
        if scaling:
            self.scaling_layer = TNN_Scaling(self.p)
        else:
            self.scaling_layer = None
            
        self.__initialize()

    # Initialize learnable parameters of TNN module.
    def __initialize(self):
        for i in range(len(self.layers)):
            for j in range(self.dim):
                nn.init.orthogonal_(self.layers[i].weight[j, :, :])
                #nn.init.xavier_normal_(self.layers[i].weight[j, :, :])
                with torch.no_grad():
                    self.layers[i].weight[j, :, :] *= 1
            if self.layers[i].bias is not None:
                nn.init.constant_(self.layers[i].bias, 0)
                
        if self.scaling_layer is not None:
            nn.init.constant_(self.scaling_layer.alpha, 1)
            
    # function to return scaling parameters
    def scaling_par(self) -> torch.Tensor:
        if self.scaling_layer is not None:
            return self.scaling_layer.alpha
        else:
            raise RuntimeError('The TNN Module does not have Scaling Parameters')

    def forward(self, w: torch.Tensor, x: torch.Tensor, 
                 bd_value: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Parameters:
            w: quadrature weights [N]
            x: quadrature points [N]
            normed: whether to normalize output
        
        Returns:
            phi: values of each dimensional FNN [dim, p, N]
        """
        # Forward process through hidden layers
        #grad_x= torch.cat( [-torch.sin(x).unsqueeze(0), torch.cos(x).unsqueeze(0)] , 0)
        #grad2_x= torch.cat(  [(-torch.cos(x)).unsqueeze(0), (-torch.sin(x)).unsqueeze(0)] , 0)
        #x = torch.cat( [ torch.cos(x*torch.pi).unsqueeze(0), torch.sin(x*torch.pi).unsqueeze(0)] , 0 )
        #x= torch.cat( [ torch.cos(x).unsqueeze(0), torch.sin(x).unsqueeze(0)] , 0 )#*torch.pi
        x= torch.cat( [ torch.cos(x).unsqueeze(0), torch.sin(x).unsqueeze(0), torch.cos(2*x).unsqueeze(0)/2, torch.sin(2*x).unsqueeze(0)/2,\
                         torch.cos(3*x).unsqueeze(0)/3, torch.sin(3*x).unsqueeze(0)/3, torch.cos(4*x).unsqueeze(0)/4, torch.sin(4*x).unsqueeze(0)/4,\
                         torch.cos(5*x).unsqueeze(0)/5, torch.sin(5*x).unsqueeze(0)/5, torch.cos(6*x).unsqueeze(0)/6, torch.sin(6*x).unsqueeze(0)/6\
                  ] , 0 )
        x= x.expand(self.dim, x.shape[0], x.shape[1])
        for i, layer in enumerate(self.layers[:-1]):
            x = layer.forward(x)
            x = self.activation(x)

        # Output layer
        phi = self.layers[-1].forward(x)
        # Apply boundary condition if exists
        if bd_value is not None:
            print("*"*10)
            phi = phi * bd_value
            
        # Normalization
        return phi

    @torch.jit.export
    def forward_with_grad(self, w: torch.Tensor, x: torch.Tensor, 
                 bd_value: Optional[torch.Tensor] = None, 
                 grad_bd_value: Optional[torch.Tensor] = None, 
                 grad2_bd_value: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute values and gradient values of each one-dimensional input FNN at each quadrature point simultaneously.
        
        Parameters:
            w: quadrature weights [N]
            x: quadrature points [N]
            normed: whether to normalize output
        
        Returns:
            phi: values of each dimensional FNN [dim, p, N]
            grad_phi: gradient values of each dimensional FNN [dim, p, N]
            grad_model: gradient w.r.t. model parameters
        """
        # Compute forward and backward process
        
        list_x: List[torch.Tensor] = []
        '''
        grad_x= torch.cat( [-torch.sin(x).unsqueeze(0), torch.cos(x).unsqueeze(0)] , 0) 
        grad2_x= torch.cat(  [(-torch.cos(x)).unsqueeze(0), (-torch.sin(x)).unsqueeze(0)] , 0)
        x= torch.cat( [ torch.cos(x).unsqueeze(0), torch.sin(x).unsqueeze(0)] , 0 )#*torch.pi
        
        
        grad_x= torch.cat( [-torch.sin(x*torch.pi).unsqueeze(0), torch.cos(x*torch.pi).unsqueeze(0)] , 0) *torch.pi
        grad2_x= torch.cat(  [(-torch.cos(x*torch.pi)).unsqueeze(0), (-torch.sin(x*torch.pi)).unsqueeze(0)] , 0)*torch.pi*torch.pi
        x= torch.cat( [ torch.cos(x*torch.pi).unsqueeze(0), torch.sin(x*torch.pi).unsqueeze(0)] , 0 )#*torch.pi
        '''
        
        grad_x= torch.cat( [-torch.sin(x).unsqueeze(0), torch.cos(x).unsqueeze(0), -torch.sin(2*x).unsqueeze(0), torch.cos(2*x).unsqueeze(0),\
                      -torch.sin(3*x).unsqueeze(0), torch.cos(3*x).unsqueeze(0), -torch.sin(4*x).unsqueeze(0), torch.cos(4*x).unsqueeze(0),\
                      -torch.sin(5*x).unsqueeze(0), torch.cos(5*x).unsqueeze(0), -torch.sin(6*x).unsqueeze(0), torch.cos(6*x).unsqueeze(0)\
                    ] , 0) #*torch.pi
        grad2_x= torch.cat(  [(-torch.cos(x)).unsqueeze(0), (-torch.sin(x)).unsqueeze(0), (-2*torch.cos(2*x)).unsqueeze(0), (-2*torch.sin(2*x)).unsqueeze(0),\
                    (-3*torch.cos(3*x)).unsqueeze(0), (-3*torch.sin(3*x)).unsqueeze(0), (-4*torch.cos(4*x)).unsqueeze(0), (-4*torch.sin(4*x)).unsqueeze(0),\
                    (-5*torch.cos(5*x)).unsqueeze(0), (-5*torch.sin(5*x)).unsqueeze(0), (-6*torch.cos(6*x)).unsqueeze(0), (-6*torch.sin(6*x)).unsqueeze(0)
                ] , 0)#*torch.pi
        
        
        x= torch.cat( [ torch.cos(x).unsqueeze(0), torch.sin(x).unsqueeze(0), torch.cos(2*x).unsqueeze(0)/2, torch.sin(2*x).unsqueeze(0)/2,\
                         torch.cos(3*x).unsqueeze(0)/3, torch.sin(3*x).unsqueeze(0)/3, torch.cos(4*x).unsqueeze(0)/4, torch.sin(4*x).unsqueeze(0)/4,\
                         torch.cos(5*x).unsqueeze(0)/5, torch.sin(5*x).unsqueeze(0)/5, torch.cos(6*x).unsqueeze(0)/6, torch.sin(6*x).unsqueeze(0)/6\
                  ] , 0 )
        
        grad_x=grad_x.expand(self.dim, x.shape[0], x.shape[1])
        grad2_x=grad2_x.expand(self.dim, x.shape[0], x.shape[1])
        x=x.expand(self.dim, x.shape[0], x.shape[1])
        '''
        x=x.unsqueeze(0)
        grad_x=torch.ones_like(x,device=x.device,dtype=x.dtype)
        grad2_x=torch.zeros_like(x,device=x.device,dtype=x.dtype)
        '''
        list_x.append(x)
        num = 0
        #grad_x = torch.ones_like(x, device=x.device, dtype=x.dtype)#self.layers[0].weight
        
        for i, layer in enumerate(self.layers[:-1]):
            
            
            grad2_x= layer.weight @ grad2_x
            grad_x = layer.weight @ grad_x
            num += self.size[i+1] * (self.size[i] + 1)
            x = layer.forward(x)
            
            grad2_x= self.activation.grad2(x)*grad_x*grad_x+self.activation.grad(x)*grad2_x
            grad_x = self.activation.grad(x) * grad_x
            list_x.append(x)
            x = self.activation(x)
        
        grad2_x= self.layers[-1].weight @ grad2_x
        grad_x = self.layers[-1].weight @ grad_x   
        #grad_x = self.activation.grad(x) * grad_x
        x = self.layers[-1].forward(x)
        
        last_idx = len(self.size) - 1
        num += self.size[last_idx] * (self.size[last_idx-1] + 1)
        
        
        
        grad_model = torch.zeros(x.size() + torch.Size([num]), device=x.device, dtype=x.dtype)
        dz = torch.eye(self.size[-1], device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
        dz = dz.expand(x.shape[0], x.shape[2], x.shape[1], x.shape[1])
        
        if bd_value is not None:
            print("*"*10)
            dz = oe.contract('k,ikjp->ikjp', bd_value, dz, backend='torch')
            grad2_x= x*grad2_bd_value+ 2* grad_x* grad_bd_value + grad2_x*bd_value
            grad_x = x*grad_bd_value+grad_x*bd_value
            x=x*bd_value
        #print(dz.shape)
        n_layers: int = len(self.layers) - 1
        #for i in range(n_layers - 2, -1, -1):
        for j, layer in enumerate(self.layers_reversed):
            i = n_layers - j
            #print([j, i+1 ,self.size[i + 1]])
            #print(layer)
            grad_model[:, :, :, num - self.size[i + 1]:num] = dz.transpose(1, 2)
            
            num = num - self.size[i + 1]
            if i == 0:
                grad_model[:, :, :, num - self.size[i + 1] * self.size[i]:num] = \
                    oe.contract('iak,ikpb->ipkba', list_x[i], dz, backend='torch').reshape(x.shape[0], self.size[-1], x.shape[2], -1)
            else:
                grad_model[:, :, :, num - self.size[i + 1] * self.size[i]:num] = \
                    oe.contract('iak,ikpb->ipkba', self.activation(list_x[i]), dz, backend='torch').reshape(x.shape[0], self.size[-1], x.shape[2], -1)
            
            num = num - self.size[i + 1] * self.size[i]
            #dz = oe.contract('iba,ikpb->ikpa', self.layers[i].weight, dz)
            dz = oe.contract('iba,ikpb->ikpa', layer.weight, dz, backend='torch')
            dz = oe.contract('ijk,ikpj->ikpj', self.activation.grad(list_x[i]), dz, backend='torch')
            #print("*"*10)
            #print(num)
        return x, grad_x, grad2_x, grad_model

    def extra_repr(self) -> str:
        return '{}\n{}'.format('Architectures of one TNN(dim={},rank={}) which has {} FNNs:'.format(self.dim, self.p, self.dim),
                'Each FNN has size: {}'.format(self.size))
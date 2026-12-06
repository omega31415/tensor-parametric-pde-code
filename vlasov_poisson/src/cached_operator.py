"""Exact batched chain rules with activations cached at one fixed theta.

No full Jacobian or full-dimensional grid is constructed. This candidate is
isolated from production until independent numerical/performance validation.
"""
import torch
from gram import GramOperator


class CachedGramOperator(GramOperator):
    def __init__(self,model,theta,nodes,weights,chunk=32):
        super().__init__(model,theta,nodes,weights)
        self.chunk=chunk
        self.layers=[]
        with torch.no_grad():
            for d,layout in enumerate(model.layout):
                k=torch.arange(1,model.harmonics+1,dtype=theta.dtype,device=theta.device)[:,None]
                z=k*model.scales[d]*nodes[d][None,:]
                h=torch.stack((z.cos()/k,z.sin()/k),dim=1).flatten(0,1)
                layers=[]
                start=d*(theta.numel()//4)
                for j,(offset,no,ni) in enumerate(layout):
                    weight=theta[offset:offset+no*ni].view(no,ni)
                    value=weight@h+theta[offset+no*ni:offset+no*ni+no,None]
                    activation=None
                    if j<len(layout)-1:
                        value=torch.tanh(value);activation=value
                    layers.append((offset-start,no,ni,weight,h,activation))
                    h=value
                self.layers.append(layers)

    def push(self,d,directions):
        # directions: (parameters, batch); return (batch, rank, nodes)
        b=directions.shape[1];t=directions.T
        dh=None
        for offset,no,ni,weight,h,activation in self.layers[d]:
            dw=t[:,offset:offset+no*ni].reshape(b,no,ni)
            db=t[:,offset+no*ni:offset+no*ni+no,None]
            v=dw@h
            if dh is not None:v=v+weight@dh
            v=v+db
            dh=v if activation is None else torch.ops.aten.tanh_backward(v,activation)
        return dh

    def pull(self,d,adj):
        b=adj.shape[0]
        result=adj.new_empty((b,self.theta.numel()//4))
        for offset,no,ni,weight,h,activation in reversed(self.layers[d]):
            delta=adj if activation is None else torch.ops.aten.tanh_backward(adj,activation)
            result[:,offset:offset+no*ni]=(delta@h.T).reshape(b,-1)
            result[:,offset+no*ni:offset+no*ni+no]=delta.sum(-1)
            adj=weight.T@delta
        return result.transpose(0,1)

    def block_diagonal_matmat(self,block,directions,chunk=None):
        def one(v):
            t=self.push(block,v)
            return self.pull(block,(self.excluded[block,block]@t)*self.weights[block])
        return self._chunks(one,directions,chunk)

    def block_column_matmat(self,block,directions,chunk=None):
        def one(v):
            t=self.push(block,v)
            cross=(self.f[block]*self.weights[block])@t.transpose(-2,-1)
            result=[]
            for i in range(4):
                adj=(self.excluded[i,i]@t if i==block else
                     (self.excluded[i,block]*cross)@self.f[i])
                result.append(self.pull(i,adj*self.weights[i]))
            return torch.cat(result)
        return self._chunks(one,directions,chunk)

    def _chunks(self,fun,v,chunk=None):
        chunk=self.chunk if chunk is None else chunk
        with torch.no_grad():
            return torch.cat([fun(v[:,j:j+chunk]) for j in range(0,v.shape[1],chunk)],dim=1)

    def action(self,direction):
        with torch.no_grad():
            size=self.theta.numel()//4
            t=[self.push(i,direction[i*size:(i+1)*size,None])[0] for i in range(4)]
            cross=[(a*w)@v.T for a,v,w in zip(self.f,t,self.weights)]
            result=[]
            for i in range(4):
                adj=self.excluded[i,i]@t[i]
                for j in range(4):
                    if i!=j:adj=adj+(self.excluded[i,j]*cross[j])@self.f[i]
                result.append(self.pull(i,(adj*self.weights[i])[None])[:,0])
            return torch.cat(result)

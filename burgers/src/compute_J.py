import torch
import opt_einsum as oe
from integration import *

'''
def getJ(w,Int_outer,phi,phi_grad,phi_else_i,phi_else_ij):
    with torch.no_grad(): 
        device=phi.device
        dtype=phi.dtye
        Int_outer,Int_prod=Int2TNN(w,alpha,phi,alpha,phi, if_sum=False)
        _,Int_prod_grad=Int2TNN(w,alpha,phi,alpha,grad_model, if_sum=False)
        _,Int_prod_grad2=Int2TNN(w,alpha,phi,alpha,grad2_model, if_sum=False)
        prod=torch.prod(Int_prod,dim=0)
        J=torch.zeros(num_update*dim,num_update*dim).to(dtype).to(device)
        Jn=torch.zeros(num_update*dim).to(dtype).to(device)
        phi_self_grad=oe.contract('k,iakm,ibkn->iabmn',w,phi_grad,phi_grad)
        phi_all_grad=oe.contract('k,iakm,ibk->iabm',w,phi_grad,phi)
        phi_all_grad_grad=oe.contract('k,iakm,ibk->iabm',w,phi_grad,grad2_model)
        for i1 in range(dim):
            #phi_else_i1=prod/Int_prod[i1,:,:]
            indices = [k for k in range(Int_prod.shape[0]) if (k != i1)]
            phi_else_i1=torch.prod(Int_prod[indices],dim=0)
            
            J[i1*num_update:(i1+1)*num_update,i1*num_update:(i1+1)*num_update]=oe.contract('pq,pqmn,pq->mn',Int_outer,phi_self_grad[i1,:,:,:,:],phi_else_i1)
            for i2 in range(i1):
                #phi_else_i1i2=phi_else_i1/Int_prod[i2,:,:]
                indices = [k for k in range(Int_prod.shape[0]) if (k != i1 and k != i2)]
                phi_else_i1i2=torch.prod(Int_prod[indices],dim=0)
                J[i1*num_update:(i1+1)*num_update,i2*num_update:(i2+1)*num_update]=oe.contract('pq,pq,pqm,pqn->mn',Int_outer,phi_else_i1i2,
                                                                                                phi_all_grad[i1,:,:,:],phi_all_grad[i2,:,:,:].transpose(1,0))
                J[i2*num_update:(i2+1)*num_update,i1*num_update:(i1+1)*num_update]=J[i1*num_update:(i1+1)*num_update,
                                                                                        i2*num_update:(i2+1)*num_update].transpose(1,0).detach().clone()
            for i2 in range(dim):
                if i1==i2:
                    Jn[i1*num_update:(i1+1)*num_update]+=oe.contract('pqm,pq,pq->m',phi_all_grad_grad[i1,:,:,:],Int_outer,phi_else_i1)
                else:
                    indices = [k for k in range(Int_prod.shape[0]) if (k != i1 and k != i2)]
                    phi_else_i1i2=torch.prod(Int_prod[indices],dim=0)
                    #phi_else_i1i2=phi_else_i1/Int_prod[i2,:,:]
                    Jn[i1*num_update:(i1+1)*num_update]+=oe.contract('pq,pq,pq,pqm->m',Int_outer,phi_else_i1i2,Int_prod_grad2[i2,:,:],phi_all_grad[i1,:,:,:])
            Jn[i1*num_update:(i1+1)*num_update]/=((dim+3)*torch.pi**2)
    return J,Jn
'''

def getJ(w,Int_outer,phi,phi_grad,phi_else_i,phi_else_ij):
    U_nabla_u=phi_grad
    phi_else_i=oe.contract('aij,ij->aij',phi_else_i,Int_outer, backend='torch')
    phi_else_ij=oe.contract('abij,ij->abij',phi_else_ij,Int_outer, backend='torch')
    
    phi_all_grad=oe.contract('k,iakl,ibk->iabl',w,U_nabla_u,phi, backend='torch')
    P_offdiag=oe.contract('abpq,apqm,bqpn->abmn',phi_else_ij,phi_all_grad,phi_all_grad, backend='torch') #pq?qp?
    cache=oe.contract('dij,djkl->dikl',phi_else_i,U_nabla_u, backend='torch')
    P_diag=oe.contract('k,dikm,dikn->dmn',w,U_nabla_u,cache, backend='torch')    
    
    P_full = P_offdiag.clone() 
    diag_indices = torch.arange(P_full.shape[0])
    P_full[diag_indices, diag_indices] = P_diag

    P_full = P_full.permute(0, 2, 1, 3).reshape(P_full.shape[0]*P_full.shape[-1],P_full.shape[0]*P_full.shape[-1])
    return P_full


def getJ_diag(Omega,phi_grad,phi_else_i,w,Int_outer):
    with torch.no_grad(): 
    
        phi_else_i=oe.contract('aij,ij->aij',phi_else_i,Int_outer, backend='torch')
        Omega_nabla_u=oe.contract('iml,ijkm->ijkl',Omega,phi_grad, backend='torch')
        cache=oe.contract('dij,djkl->dikl',phi_else_i,Omega_nabla_u, backend='torch')
        Y=oe.contract('k,djkm,djkl->dml',w,phi_grad,cache, backend='torch')
        U,_=torch.linalg.qr(Y,mode='reduced')
    return U

def getP(U,w,Int_outer,phi,phi_grad,phi_else_i,phi_else_ij):
    U_nabla_u=oe.contract('iml,ijkm->ijkl',U,phi_grad, backend='torch')
    phi_else_i=oe.contract('aij,ij->aij',phi_else_i,Int_outer, backend='torch')
    phi_else_ij=oe.contract('abij,ij->abij',phi_else_ij,Int_outer, backend='torch')
    
    phi_all_grad=oe.contract('k,iakl,ibk->iabl',w,U_nabla_u,phi, backend='torch')
    P_offdiag=oe.contract('abpq,apqm,bqpn->abmn',phi_else_ij,phi_all_grad,phi_all_grad, backend='torch') #pq?qp?
    cache=oe.contract('dij,djkl->dikl',phi_else_i,U_nabla_u, backend='torch')
    P_diag=oe.contract('k,dikm,dikn->dmn',w,U_nabla_u,cache, backend='torch')    
    
    P_full = P_offdiag.clone() 
    diag_indices = torch.arange(P_full.shape[0])
    P_full[diag_indices, diag_indices] = P_diag

    P_full = P_full.permute(0, 2, 1, 3).reshape(P_full.shape[0]*P_full.shape[-1],P_full.shape[0]*P_full.shape[-1])
    return P_diag,P_offdiag,P_full

def getb_Burgers(w,Int_outer, alpha,phi,phi_grad,grad_model,grad2_model,phi_else_i,phi_else_ij):
    Int_outer3= torch.einsum('i,j,k->ijk',alpha,alpha,alpha)
    
    
    b=torch.zeros(phi.shape[0],phi_grad.shape[-1],device=phi.device,dtype=phi.dtype)
    b[0]+=oe.contract('pq,pqm,pq->m',Int_outer,\
          oe.contract('n,pnm,qn->pqm',w,phi_grad[0],grad2_model[0], backend='torch'),\
          oe.contract('n,pn,qn->pq',w,phi[1],phi[1], backend='torch'), backend='torch')
    b[0]+=oe.contract('pq,pqm,pq->m',Int_outer,\
          oe.contract('n,pnm,qn->pqm',w,phi_grad[0],phi[0], backend='torch'),\
          oe.contract('n,pn,qn->pq',w,phi[1],grad2_model[1], backend='torch'), backend='torch')
    b[1]+=oe.contract('pq,pqm,pq->m',Int_outer,\
          oe.contract('n,pnm,qn->pqm',w,phi_grad[1],grad2_model[1], backend='torch'),\
          oe.contract('n,pn,qn->pq',w,phi[0],phi[0], backend='torch'), backend='torch')
    b[1]+=oe.contract('pq,pqm,pq->m',Int_outer,\
          oe.contract('n,pnm,qn->pqm',w,phi_grad[1],phi[1], backend='torch'),\
          oe.contract('n,pn,qn->pq',w,phi[0],grad2_model[0], backend='torch'), backend='torch')
          
    b=b*0.01
    
    cache1=oe.contract('n,pn,qn,rn->pqr',w,phi[1],phi[1],phi[1], backend='torch')
    cache=oe.contract('pqr,pqr->pqr',Int_outer3,cache1, backend='torch')
    b[0]-=oe.contract('pqr,pqrm->m',cache,\
            oe.contract('n,pnm,qn,rn->pqrm',w,phi_grad[0],phi[0],grad_model[0], backend='torch'), backend='torch')
    
    cache1=oe.contract('n,pn,qn,rn->pqr',w,phi[1],phi[1],grad_model[1], backend='torch')
    cache=oe.contract('pqr,pqr->pqr',Int_outer3,cache1, backend='torch')        
    b[0]-=oe.contract('pqr,pqrm->m',cache,\
            oe.contract('n,pnm,qn,rn->pqrm',w,phi_grad[0],phi[0],phi[0], backend='torch'),backend='torch')
    
    cache1=oe.contract('n,pn,qn,rn->pqr',w,phi[0],phi[0],phi[0], backend='torch')
    cache=oe.contract('pqr,pqr->pqr',Int_outer3,cache1, backend='torch')          
    b[1]-=oe.contract('pqr,pqrm->m',cache,\
            oe.contract('n,pnm,qn,rn->pqrm',w,phi_grad[1],phi[1],grad_model[1], backend='torch'), backend='torch')
            
    cache1=oe.contract('n,pn,qn,rn->pqr',w,phi[0],phi[0],grad_model[0], backend='torch')
    cache=oe.contract('pqr,pqr->pqr',Int_outer3,cache1, backend='torch')                   
    b[1]-=oe.contract('pqr,pqrm->m',cache,\
            oe.contract('n,pnm,qn,rn->pqrm',w,phi_grad[1],phi[1],phi[1], backend='torch'), backend='torch')
    
    
          
    return b
def getb(w,Int_outer,alpha,phi,phi_grad,grad2_model,phi_else_i,phi_else_ij):
    #b=torch.zeros(phi_grad.shape[-1]*phi_grad.shape[0],device=phi.device,dtype=phi.dtype)
    _,Int_prod_grad2=Int2TNN(w,alpha,phi,alpha,grad2_model, if_sum=False)
    phi_else_i=oe.contract('aij,ij->aij',phi_else_i,Int_outer, backend='torch')
    phi_else_ij=oe.contract('abij,ij->abij',phi_else_ij,Int_outer, backend='torch')
    
    phi_all_grad_grad=oe.contract('k,iakm,ibk->iabm',w,phi_grad,grad2_model, backend='torch')
    phi_all_grad=oe.contract('k,iakm,ibk->iabm',w,phi_grad,phi, backend='torch')
    b=oe.contract('dpqm,dpq->dm',phi_all_grad_grad,phi_else_i, backend='torch')+\
        oe.contract('ijpq,jpq,ipqm->im',phi_else_ij,Int_prod_grad2,phi_all_grad, backend='torch')
    return b/((b.shape[0]+3)*torch.pi**2)
def getb_Trans(w,Int_outer,alpha,phi,phi_grad,grad_model,phi_else_i,phi_else_ij):
    #b=torch.zeros(phi_grad.shape[-1]*phi_grad.shape[0],device=phi.device,dtype=phi.dtype)
    _,Int_prod_grad=Int2TNN(w,alpha,phi,alpha,grad_model, if_sum=False)
    phi_else_i=oe.contract('aij,ij->aij',phi_else_i,Int_outer, backend='torch')
    phi_else_ij=oe.contract('abij,ij->abij',phi_else_ij,Int_outer, backend='torch')
    
    phi_all_grad_grad=oe.contract('k,iakm,ibk->iabm',w,phi_grad,grad_model, backend='torch')
    phi_all_grad=oe.contract('k,iakm,ibk->iabm',w,phi_grad,phi, backend='torch')
    b=oe.contract('dpqm,dpq->dm',phi_all_grad_grad,phi_else_i, backend='torch')+\
        oe.contract('ijpq,jpq,ipqm->im',phi_else_ij,Int_prod_grad,phi_all_grad, backend='torch')
    return  b
    
    
    
def getJx(w,Int_outer,phi,phi_grad,phi_else_i,phi_else_ij,x):
    
    phi_else_i=oe.contract('aij,ij->aij',phi_else_i,Int_outer, backend='torch')
    phi_else_ij=oe.contract('abij,ij->abij',phi_else_ij,Int_outer, backend='torch')
    
    C=oe.contract('am,aikm->aik',x,phi_grad, backend='torch')
    #C=torch.einsum('am,aikm->aik',x,phi_grad)
    M=oe.contract('k,bik,bjk->bij',w,phi,C, backend='torch')
    gamma=oe.contract('aij,ajk->aik',phi_else_i,C, backend='torch')+\
        oe.contract('abij,ajk,bij->aik',phi_else_ij,phi,M, backend='torch')
    Jx=oe.contract('k,aik,aikm->am',w,gamma,phi_grad, backend='torch')
    return Jx
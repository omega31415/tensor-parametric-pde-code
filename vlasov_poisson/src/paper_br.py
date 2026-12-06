"""VP adapter for the released paper Block-Range, SVD-free Nyström PCG.

The numerical release is loaded unchanged, with its SHA-256 checked. Four
blocks correspond exactly to the four one-dimensional subnetwork parameters.
Block callbacks batch eight matrix-free column actions at a time; this preserves
the algorithm but does not claim the optimized Burgers throughput.
"""
import hashlib
import importlib.util
from pathlib import Path
import sys
import time
import torch

RELEASE=Path(__file__).resolve().parents[2]/'burgers/src/br_pcg.py'
EXPECTED='882aec125eea808ca4f46c93126a18ef8a8d8e5b7dc253f64bef3f248bbbb3b1'
_release=None


def load_release():
    global _release
    if _release is None:
        if hashlib.sha256(RELEASE.read_bytes()).hexdigest()!=EXPECTED:
            raise RuntimeError('released BR core checksum mismatch')
        spec=importlib.util.spec_from_file_location('vp_paper_br_release',RELEASE)
        _release=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=_release
        spec.loader.exec_module(_release)
    return _release


def solve(operator,rhs,ridge,rtol,atol,max_iter,refresh,local_rank,seed,mode='range'):
    release=load_release();start=time.perf_counter()
    n=len(rhs);size=n//4
    if n%4 or local_rank<1 or local_rank>size:
        raise ValueError('invalid equal subnetwork block rank')
    column=operator.block_column_matmat
    diagonal=operator.block_diagonal_matmat
    generator=torch.Generator(device=rhs.device).manual_seed(seed)
    if mode=='range':
        basis,bd=release.build_block_range_basis(diagonal,[size]*4,local_rank,
                             generator=generator,dtype=rhs.dtype,device=rhs.device)
        sample,core,sd=release.build_block_nystrom_sample(column,basis,[size]*4,bd.effective_ranks)
        effective=list(bd.effective_ranks)
    elif mode=='global':
        basis=torch.linalg.qr(torch.randn(n,4*local_rank,generator=generator,
                              dtype=rhs.dtype,device=rhs.device),mode='reduced').Q
        sample=operator.matmat(basis)
        core=basis.T@sample;core=(core+core.T)/2
        effective=[]
    else:raise ValueError('unknown sketch mode')
    factors=release.build_stable_nystrom(None,basis,ridge,sample_matrix=sample,
                     core_matrix=core,test_matrix_is_orthonormal=True,
                     ritz_inverse_iterations=12)
    build_seconds=time.perf_counter()-start
    result=release.pcg(operator.action,rhs,ridge,
                       preconditioner_fused=lambda r:release.apply_nystrom_inverse_fused(factors,r),
                       rtol=rtol,atol=atol,max_iter=max_iter,residual_refresh=refresh)
    residual=rhs-operator.action(result.x)-ridge*result.x
    norm=float(rhs.norm())
    accepted=float(residual.norm())<=max(atol,rtol*norm)
    info=dict(solver='released_paper_BR_PCG' if mode=='range' else 'released_Global_PCG',
              preconditioner='Block_Range_SVD_free_Nystrom' if mode=='range' else 'Global_SVD_free_Nystrom',
              release_sha256=EXPECTED,local_rank=local_rank,
              matmat_chunk_size=8,
              block_callback='direct_local_JVP_VJP_no_zero_padding',
              effective_local_ranks=effective,
              sketch_rank=factors.sketch_rank,sketch_seed=seed,ridge=ridge,rtol=rtol,atol=atol,
              max_iter=max_iter,iterations=result.iterations,rhs_norm=norm,
              true_residual_norm=float(residual.norm()),
              true_relative_residual=float(residual.norm())/max(norm,1e-300),
              unregularized_relative_residual=float((residual+ridge*result.x).norm())/max(norm,1e-300),
              converged=accepted,breakdown=result.breakdown,
              preconditioner_build_seconds=build_seconds,seconds=time.perf_counter()-start,
              stabilization_shift=factors.stabilization_shift,
              preconditioner_jitter=factors.preconditioner_jitter,
              preconditioner_scale=factors.preconditioner_scale,
              orthogonality_error=factors.orthogonality_error,
              cholesky_attempts=factors.cholesky_attempts,
              true_residual_iterations=result.true_residual_iterations,
              true_residual_history=result.true_residual_history)
    if not accepted:
        error=RuntimeError(f'Paper BR-PCG did not converge: relative residual {info["true_relative_residual"]}')
        error.diagnostics=info
        raise error
    return result.x,info

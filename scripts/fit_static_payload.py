"""Fit mass and first moments from read_static_payload.cpp files, offline only."""
import sys
from pathlib import Path
import numpy as np


def sample(path):
    a = np.loadtxt(path)
    if a.shape != (1500, 93) or not np.isfinite(a).all():
        raise ValueError(f"{path}: incomplete or nonfinite")
    if not (np.all(np.diff(a[:, 0]) > 0) and np.ptp(a[:, 0]) < 2500):
        raise ValueError(f"{path}: irregular timing")
    A = a[:, 29:57].reshape(-1, 4, 7).transpose(0, 2, 1)
    ref = a[:, 76:77] * np.column_stack((np.ones(len(a)), a[:, 77:80]))
    # Some libfranka builds reuse the previous payload at m=0. Reconstruct
    # the unloaded model from the 1 kg and configured-load predictions.
    base = a[:, 22:29].copy()
    if not np.allclose(np.einsum('ijk,ik->ij', A, ref), a[:, 86:93]-base, atol=1e-6):
        unit = base + A[:,:,0]
        mass = ref[:,0:1]
        if np.any(abs(1-mass)<.05) or not np.allclose(base[1:],a[1:,86:93],atol=1e-6):
            raise ValueError('unexpected model mismatch')
        slope = (unit-a[:,86:93]+np.einsum('ijk,ik->ij',A[:,:,1:],ref[:,1:]))/(1-mass)
        if not np.allclose(slope[0],A[0,:,0],atol=1e-6) or np.max(np.ptp(slope,axis=0))>.01:
            raise ValueError('invalid mass slope')
        A[:,:,0] = slope
        base = unit-slope
    if not np.allclose(np.einsum('ijk,ik->ij', A, ref), a[:, 86:93]-base, atol=1e-6):
        raise ValueError(f"{path}: inconsistent gravity model")
    direction = a[:, 57:73].mean(0).reshape(4,4,order='F')[:3,:3].T @ a[:,73:76].mean(0)
    direction /= np.linalg.norm(direction)
    y = a[:, 15:22]-base
    print(path.name, 'gravity in flange', direction.round(3), 'max joint SD Nm', round(y.std(0).max(),4))
    return A.mean(0), y.mean(0), ref.mean(0), direction


def fit(A, y):
    # Eliminate constant joint offsets by centering across static poses.
    X = (A-A.mean(0)).reshape(-1,4)
    t = (y-y.mean(0)).ravel()
    p, _, rank, s = np.linalg.lstsq(X,t,rcond=1e-5)
    if rank < 4 or p[0] <= 0:
        raise ValueError('insufficient excitation or nonphysical fit')
    return p, (y-A@p).mean(0), s


def physical(p):
    return np.r_[p[0],1000*p[1:]/p[0]]


def main(folder):
    paths = sorted(Path(folder).glob('*.dat'))
    if not paths:
        raise ValueError('no samples')
    A,y,ref,d = map(np.array,zip(*(sample(f) for f in paths)))
    if not np.allclose(ref,ref[0],atol=1e-6):
        raise ValueError('configuration changed')
    print('angles vs first, deg',np.degrees(np.arccos(np.clip(d@d[0],-1,1))).round(1))
    print('raw singular values',np.linalg.svd(A.reshape(-1,4),compute_uv=False).round(4))
    if len(paths)<4:
        print('Collect more independent orientations before fitting.')
        return
    p,b,s=fit(A,y)
    print('existing kg and mm', physical(ref[0]).round(4))
    print('uncompensated RMS Nm (existing, fit)', *[
        round(np.mean((y-A@v)**2)**.5,4) for v in (ref[0],p)])
    print('diagnostic only: mass kg, flange COM mm',physical(p).round(4))
    print('offsets Nm',b.round(4),'centered singular values',s.round(4))
    err=[]; baseline=[]; estimates=[]
    for i in range(len(paths)):
        keep=np.arange(len(paths))!=i
        pi,bi,_=fit(A[keep],y[keep])
        estimates.append(physical(pi))
        err.append(y[i]-A[i]@pi-bi)
        baseline.append(y[i]-A[i]@ref[i]-(y[keep]-A[keep]@ref[i]).mean(0))
    print('leave-one-out estimate range',np.ptp(estimates,axis=0).round(4))
    print('held-out torque RMSE Nm (existing, fit)',*[round(np.mean(np.square(x))**.5,4) for x in (baseline,err)])
    print('held-out individual estimates [kg, mm, mm, mm]',np.array(estimates).round(4))
    print('per pose RMSE Nm',np.sqrt(np.mean(np.square(err),axis=1)).round(4))


if __name__=='__main__':
    main(sys.argv[1])

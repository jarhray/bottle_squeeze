"""Offline FR3 diagnostic. No robot interfaces. SI units, fixed hand, no contact.
Each independent NPZ: t (seconds), q, dq, tau_J (N x 7, measured, synchronized).
The final recording is reserved for validation. No configuration is generated.
"""
import argparse
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.signal import savgol_filter


def regress(model, q, dq, ddq):
    """Return bare joint torques and payload regressor about flange origin."""
    data = model.createData()
    frame = model.frames[model.getFrameId("link8")]
    j = frame.parentJoint
    f = frame.placement
    if model.nv != 7 or j != 7:
        raise ValueError("Expected the bare seven-axis FR3 model")
    bare = np.empty_like(q, dtype=float)
    Y = np.empty((len(q), 7, 10))
    for i, (x, v, a) in enumerate(zip(q, dq, ddq)):
        bare[i] = pin.rnea(model, data, x, v, a)
        B = pin.bodyRegressor(f.actInv(data.v[j]), f.actInv(data.a_gf[j]))
        J = f.actionInverse @ pin.computeJointJacobian(model, data, x, j)
        Y[i] = J.T @ B
    return bare, Y


def load(path, model, window_s):
    with np.load(path, allow_pickle=False) as z:
        t, q, v, tau = (np.asarray(z[k], float) for k in ('t','q','dq','tau_J'))
    if t.ndim != 1 or any(x.shape != (len(t),7) for x in (q,v,tau)):
        raise ValueError("Expected t[N], q/dq/tau_J[N,7]")
    if not all(np.isfinite(x).all() for x in (t,q,v,tau)):
        raise ValueError("Nonfinite samples")
    dt = np.median(np.diff(t))
    if dt <= 0 or np.max(abs(np.diff(t)-dt)) > dt*.05:
        raise ValueError("Nonuniform or missing samples")
    w = int(round(window_s/dt)) | 1
    if w < 7 or len(t) < 5*w:
        raise ValueError("Insufficient sampling rate or duration for smoothing")
    def filt(x, order=0):
        return savgol_filter(x,w,3,deriv=order,delta=dt,axis=0)[w:-w]
    b,Y = regress(model,filt(q),filt(v),filt(v,1))
    return Y, filt(tau)-b


def fit(Y, y):
    # Eliminate a constant torque offset per joint. No friction compensation.
    X = (Y-Y.mean(axis=0)).reshape(-1,10)
    z = (y-y.mean(axis=0)).ravel()
    p,_,rank,s = np.linalg.lstsq(X,z,rcond=1e-8)
    if rank != 10 or p[0] <= 0:
        raise ValueError(f"Insufficient excitation or invalid mass, rank {rank}/10")
    inertia = pin.Inertia.FromDynamicParameters(p)
    C = inertia.inertia
    if np.min(np.linalg.eigvalsh(.5*np.trace(C)*np.eye(3)-C)) <= 0:
        raise ValueError("Nonphysical inertia, check data/model")
    return p, (y-Y@p).mean(axis=0), s


def check(model):
    # Independent random states only, not a trajectory or motion targets.
    rng = np.random.default_rng(124)
    q,v,a = rng.normal(size=(3,300,7))
    ref = pin.Inertia(1.2,np.array([.02,-.004,.09]),
                      np.array([[.004,.0002,.0001],[.0002,.0038,0],[.0001,0,.002]]))
    loaded = model.copy()
    loaded.appendBodyToJoint(7,ref,model.frames[model.getFrameId('link8')].placement)
    d = loaded.createData()
    y = np.array([pin.rnea(loaded,d,*row).copy() for row in zip(q,v,a)])
    b,Y = regress(model,q,v,a)
    p,_,_ = fit(Y,y-b+np.arange(7)*.02)
    np.testing.assert_allclose(p,ref.toDynamicParameters(),atol=1e-11)
    print('Synthetic inverse dynamics test passed, max parameter error',max(abs(p-ref.toDynamicParameters())))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model')
    ap.add_argument('logs',nargs='*',type=Path)
    ap.add_argument('--static',type=Path)
    ap.add_argument('--self-test',action='store_true')
    args = ap.parse_args()
    model = pin.buildModelFromUrdf(args.model)
    if args.self_test:
        check(model)
    if args.static:
        records = np.array([np.loadtxt(f).mean(0) for f in sorted(args.static.glob('*.dat'))])
        model.gravity.linear = records[0,73:76]
        q = records[:,1:8]
        _,Y = regress(model,q,np.zeros_like(q),np.zeros_like(q))
        print('Static poses',len(q),'inertia rank',np.linalg.matrix_rank(Y[:,:,4:].reshape(-1,6),tol=1e-10),'/6')
        print('Static full rank',np.linalg.matrix_rank(Y.reshape(-1,10),tol=1e-10),'/10')
    if args.logs:
        if len(set(f.resolve() for f in args.logs)) < 2:
            ap.error('Require independent training and validation logs')
        for window in (.041,.081,.121):
            data = [load(f,model,window) for f in args.logs]
            X,y = (np.concatenate(x) for x in zip(*data[:-1]))
            p,bias,s = fit(X,y)
            I = pin.Inertia.FromDynamicParameters(p)
            V,tau = data[-1]
            print('Diagnostic only, smoothing seconds',window,'singular values',s)
            print('Mass kg',I.mass,'CoM m',I.lever,'CoM tensor kg m^2',I.inertia)
            print('Validation joint RMSE Nm',np.sqrt(np.mean((tau-V@p-bias)**2,axis=0)))

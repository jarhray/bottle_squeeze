"""Offline only. No FCI or ROS interfaces. Run from the project root."""
from pathlib import Path
import runpy
import contextlib
import io
import numpy as np
import pinocchio as pin
import coal
from scipy.spatial import ConvexHull
from identify_payload_offline import regress

root=Path('recordings/inertia_1217')
model=pin.buildModelFromUrdf(str(root/'fr3.urdf'))
q0=np.array([.0186578,-.580973,.0900685,-2.27475,.0544687,1.81371,.81301])
# A hypothetical test body, not measured inertia.
body=pin.Inertia(1.249,np.array([.0235,.0039,.0953]),np.array([
    [.0045,.00016,-.00024],[.00016,.0041,.00011],[-.00024,.00011,.0016]]))
p=body.toDynamicParameters()


def trial(seed,scale):
    t=np.arange(24001)/1000
    u=np.clip(np.minimum(t,24-t)/3,0,1)
    gate=u**4*(35-84*u+70*u**2-20*u**3)
    freq=np.array([.23,.31,.37,.43,.61,.73,.89])*scale
    phase=np.random.default_rng(seed).uniform(-np.pi,np.pi,7)
    wave=2*np.pi*t[:,None]*freq+phase
    amplitude=np.array([.022,.028,.022,.035,.070,.064,.074])/scale
    q=q0+gate[:,None]*amplitude*(.76*np.sin(wave)+.24*np.sin(1.53*wave+.7))
    v=np.gradient(q,.001,axis=0)
    a=np.gradient(v,.001,axis=0)
    return t,q,v,a


def hull(points):
    h=ConvexHull(points)
    pts=coal.StdVec_Vec3s()
    for x in points[h.vertices]:
        pts.append(x)
    indices={v:i for i,v in enumerate(h.vertices)}
    faces=coal.StdVec_Triangle()
    for tri,eq in zip(h.simplices,h.equations):
        a,b,c=points[tri]
        if np.cross(b-a,c-a)@eq[:3]<0:
            tri=tri[::-1]
        faces.append(coal.Triangle(*(indices[i] for i in tri)))
    return coal.Convex(pts,faces),points[h.vertices]


def geometry():
    meshes=Path.home()/'ws_franka/src/franka_description/meshes/robots/fr3v2_1/collision'
    loader=coal.MeshLoader()
    def points(path):
        mesh=loader.load(str(path))
        return mesh.vertices().copy()
    shapes=[hull(points(meshes/f'link{i}.stl')) for i in range(8)]
    with contextlib.redirect_stdout(io.StringIO()):
        hand=runpy.run_path('recordings/com_1217/hand_inertia.py')
    cloud=[]
    for link in hand['r'].findall('link'):
        for col in link.findall('collision'):
            geom=col.find('geometry/mesh')
            file=Path(geom.get('filename')).name
            x=points(Path('bottle_squeeze_research/fr3_sim2real/assets/robots/rh5dg2/meshes')/file)
            tr=hand['T'][link.get('name')]@hand['pose'](col.find('origin'))
            cloud.append(x@tr[:3,:3].T+tr[:3,3])
    return shapes+[hull(np.vstack(cloud))]


def clearances(q,shapes):
    d=model.createData()
    ids=[model.getFrameId(f'link{i}') for i in range(9)]
    bottle=coal.Cylinder(.05,.25)
    bt=coal.Transform3s(np.eye(3),np.array([.487,-.186,.105]))
    worst={'nonadjacent':(10,None),'table':(10,None),'bottle':(10,None)}
    req=coal.DistanceRequest()
    for k,x in enumerate(q[::10]):
        pin.framesForwardKinematics(model,d,x)
        transforms=[]
        for i,(mesh,vertices) in enumerate(shapes):
            f=d.oMf[ids[i]]
            tr=coal.Transform3s(f.rotation,f.translation)
            transforms.append(tr)
            if i:
                z=(vertices@f.rotation[2]).min()+f.translation[2]+.02
                worst['table']=min(worst['table'],(z,(i,k)))
            dist=coal.distance(mesh,tr,bottle,bt,req,coal.DistanceResult())
            worst['bottle']=min(worst['bottle'],(dist,(i,k)))
            for j in range(i-1):
                dist=coal.distance(mesh,tr,shapes[j][0],transforms[j],req,coal.DistanceResult())
                worst['nonadjacent']=min(worst['nonadjacent'],(dist,(i,j,k)))
    print('clearance m, link indices and 10ms tick',worst)


def uncertainty(Y,noise):
    # Use the same filtering-free inverse dynamics as an optimistic benchmark.
    X=(Y-Y.mean(0)).reshape(-1,10)
    print('centered rank, condition',np.linalg.matrix_rank(X),np.linalg.cond(X))
    P=np.linalg.pinv(X)
    estimates=[]
    rng=np.random.default_rng(77)
    for _ in range(60):
        residual=np.concatenate([noise[i] for i in rng.integers(0,len(noise),17)])[:len(Y)]
        estimates.append(p+P@residual.ravel())
    estimates=np.array(estimates)
    def evaluate(label,params):
        tensors=np.array([pin.Inertia.FromDynamicParameters(e).inertia for e in params])
        errors=np.linalg.norm(tensors-body.inertia,axis=(1,2))/np.linalg.norm(body.inertia)
        print(label,'relative tensor error median and p95',np.percentile(errors,[50,95]))
    evaluate('static noise only',estimates)
    # Fixed posture-dependent torque residuals are unknown; test a small
    # coherent error aligned with the least observable inertia direction.
    U=X[:,4:]-X[:,:4]@np.linalg.lstsq(X[:,:4],X[:,4:],rcond=None)[0]
    _,s,V=np.linalg.svd(U,full_matrices=False)
    perturbation=U@V[-1]
    print('inertia singular values',s)
    evaluate('adverse 0.0005 Nm RMS coherent residual',estimates+P@(perturbation*.0005/np.std(perturbation)))


def speed_margin(q,v):
    from xml.etree import ElementTree
    nodes=ElementTree.parse(root/'fr3.urdf').findall('.//position_based_velocity_limits')
    decel=np.array([float(x.get('deceleration_limit')) for x in nodes])
    offset=np.array([float(x.get('velocity_offset')) for x in nodes])
    def bound(delta):
        return np.clip(np.sqrt(np.maximum(0,2*decel*delta))-offset,0,model.velocityLimit)-.05
    return min((bound(model.upperPositionLimit-q)-v).min(),(bound(q-model.lowerPositionLimit)+v).min())


def filtered_regression(model,path,window_s):
    """Average both sides of inverse dynamics over the same windows."""
    from scipy.signal import savgol_filter
    with np.load(path) as z:
        t,q,v,y=(z[k] for k in ('t','q','dq','tau_J'))
    dt=np.median(np.diff(t))
    width=int(round(window_s/dt))|1
    def smooth(x):
        return savgol_filter(x,width,3,axis=0)[width:-width]
    # Differentiating raw velocity produces errors dominated by high frequencies.
    # Filter complete equations, then project onto Fourier harmonics of this trial.
    bare,Y=regress(model,q,v,np.gradient(v,dt,axis=0))
    target=smooth(y-bare)
    X=smooth(Y)
    n=len(X)
    modes=np.arange(1,int(3*n*dt)+1)
    phi=np.exp(-2j*np.pi*np.outer(modes,np.arange(n))/n)
    phi=np.vstack((phi.real,phi.imag))
    return (phi@X.reshape(n,-1)).reshape(-1,7,10),phi@target


def pipeline():
    from identify_payload_offline import fit,load
    from tempfile import TemporaryDirectory
    # Independent forward torque generation, fixed known simulated body.
    loaded=model.copy()
    loaded.appendBodyToJoint(7,body,model.frames[model.getFrameId('link8')].placement)
    data=loaded.createData()
    samples=np.array([np.loadtxt(f)[:,1:22] for f in sorted(Path('recordings/com_1217').glob('*.dat'))])
    samples-=samples.mean(axis=1,keepdims=True)
    with TemporaryDirectory() as tmp:
        paths=[]
        for seed,scale in [(12,1.),(18,1.35)]:
            t,q,v,a=trial(seed,scale)
            tau=np.array([pin.rnea(loaded,data,*row).copy() for row in zip(q,v,a)])
            noise=np.vstack(samples[np.random.default_rng(seed).integers(0,len(samples),17)])[:len(q)]
            path=Path(tmp)/f'synthetic_{seed}.npz'
            np.savez(path,t=t,q=q+noise[:,:7],dq=v+noise[:,7:14],tau_J=tau+noise[:,14:])
            paths.append(path)
        for window in (.041,.081,.121):
            X,y=load(paths[0],model,window)
            V,test=load(paths[1],model,window)
            try:
                estimate,bias,_=fit(X,y)
            except ValueError as e:
                print('pipeline',window,e)
                continue
            C=pin.Inertia.FromDynamicParameters(estimate).inertia
            print('pipeline A to B',window,'tensor relative error',np.linalg.norm(C-body.inertia)/np.linalg.norm(body.inertia),
                  'validation torque RMSE',np.sqrt(np.mean((test-V@estimate-bias)**2)))


        for window in (.041,.081,.121):
            X,y=filtered_regression(model,paths[0],window)
            V,test=filtered_regression(model,paths[1],window)
            e=np.linalg.lstsq(X.reshape(-1,10),y.ravel(),rcond=None)[0]
            C=pin.Inertia.FromDynamicParameters(e).inertia
            print("spectral A to B",window,"tensor relative error",np.linalg.norm(C-body.inertia)/np.linalg.norm(body.inertia),
                  "relative heldout spectrum residual",np.linalg.norm(test-V@e)/np.linalg.norm(test),
                  "physical",np.linalg.eigvalsh(.5*np.trace(C)*np.eye(3)-C).min()>0)


if __name__=='__main__':
    shapes=geometry()
    noise=np.array([np.loadtxt(path)[:,15:22] for path in sorted(Path('recordings/com_1217').glob('*.dat'))])
    noise-=noise.mean(axis=1,keepdims=True)
    for seed,scale in [(12,1.),(18,1.35)]:
        print('trial',seed,scale,flush=True)
        t,q,v,a=trial(seed,scale)
        bare,Y=regress(model,q,v,a)
        torque=bare+Y@p
        print('joint margin rad',min((q-model.lowerPositionLimit).min(),(model.upperPositionLimit-q).min()))
        print('max speed, acceleration, jerk',abs(v).max(),abs(a).max(),abs(np.gradient(a,.001,axis=0)).max())
        print('peak ideal torque / URDF effort limits',np.max(abs(torque)/model.effortLimit,axis=0))
        print('peak torque derivative',abs(np.gradient(torque,.001,axis=0)).max())
        print('directional speed margin rad/s',speed_margin(q,v))
        clearances(q,shapes)
        uncertainty(Y,noise)
    pipeline()

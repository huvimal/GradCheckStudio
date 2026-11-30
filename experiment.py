import numpy as np
from common import *

def objective(theta,x,y):
    w=theta[:6].reshape(3,2);v=theta[6:];h=np.tanh(x@w);p=sigmoid(h@v);loss=float(-np.mean(y*np.log(p+1e-12)+(1-y)*np.log(1-p+1e-12)))
    dz=(p-y)/len(x);gv=h.T@dz;gw=x.T@((dz[:,None]*v)*(1-h*h));return loss,np.r_[gw.ravel(),gv]
def run():
    r=rng(59);x=r.normal(size=(12,3));y=r.integers(0,2,12);theta=r.normal(0,.2,8);loss,analytic=objective(theta,x,y);numeric=[];eps=1e-5
    for i in range(len(theta)):
        offset=np.zeros(len(theta));offset[i]=eps;numeric.append((objective(theta+offset,x,y)[0]-objective(theta-offset,x,y)[0])/(2*eps))
    numeric=np.array(numeric);error=float(abs(numeric-analytic).max());broken=analytic.copy();broken[0]*=-1
    return {'max_gradient_error':error,'injected_sign_bug_error':float(abs(numeric-broken).max()),'loss_before':loss,'loss_after_step':objective(theta-.1*analytic,x,y)[0],
            'checks':[check(error<1e-6,'Analytic two-layer gradient matches central differences'),check(abs(numeric-broken).max()>1e-4,'Injected gradient sign error detected')],
            'scope':'Small tanh-network finite-difference audit in float64. Not proof of correctness for arbitrary autodiff graphs or nondifferentiable operations.'}

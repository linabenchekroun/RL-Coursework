"""Figures 5a and 7a. Independent reconstruction from Appendix C and Exercise 11.3.
The seven-state process never terminates. We count one sampled transition as one update.
"""
from pathlib import Path
import jax
import jax.numpy as jnp
import optax
import numpy as np

# No affine LayerNorm parameters. L2 is applied only to the two output columns.
conditions = {'LayerNorm':(True,0.), 'LayerNorm + L2':(True,0.001),
              'LayerNorm + higher L2':(True,0.01),'No norm':(False,0.),
              'No norm + L2':(False,0.001)}
steps=5000
features=jnp.concatenate((jnp.diag(jnp.array([2.]*6+[1.])),jnp.array([[1.]]*6+[[2.]])),axis=1)

def trial(key, layer_norm, l2):
    k1,k2,k3=jax.random.split(key,3)
    params=(jax.random.normal(k1,(8,16))/jnp.sqrt(8.),jax.random.normal(k2,(16,2))/4)
    # Uniform next state is equivalent to solid with probability 1/7 (lower)
    # or dashed with probability 6/7 (uniform upper). All rewards are zero.
    states=jax.random.randint(k3,(steps+1,),0,7)
    tx=optax.radam(learning_rate=0.05)
    def predict(p):
        hidden=features @ p[0]
        centered=hidden-hidden.mean(-1,keepdims=True)
        z=centered/jnp.sqrt(jnp.mean(centered**2,-1,keepdims=True)+1e-5)
        return jax.nn.relu(jnp.where(layer_norm,z,hidden)) @ p[1]
    def loss(p,s,sp):
        q=predict(p)
        target=jax.lax.stop_gradient(.99*jnp.max(q[sp]))
        residual=(target-q[s,(sp==6).astype(int)])**2
        return .5*(residual+l2*jnp.sum(p[1]**2)),(residual,jnp.mean(q**2))
    def update(carry,transition):
        p,opt=carry
        (_,measure),g=jax.value_and_grad(loss,has_aux=True)(p,*transition)
        delta,opt=tx.update(g,opt,p)
        return (optax.apply_updates(p,delta),opt),measure
    return jax.lax.scan(update,(params,tx.init(params)),(states[:-1],states[1:]))[1]

if __name__=='__main__':
    batch=jax.jit(jax.vmap(trial,in_axes=(0,None,None)))
    keys=jax.random.split(jax.random.PRNGKey(0),10)
    paths=[]
    for name,setting in conditions.items():
        result=np.array(batch(keys,*setting))
        assert result.shape==(2,10,steps) and np.isfinite(result).all(),name
        paths.append(result)
        print(name,'last 100 updates, TD error squared and mean Q squared',result[:,:,-100:].mean((1,2)))
    dest=Path(__file__).resolve().parents[1]/'analysis/data/baird.npz'
    with dest.open('xb') as f:
        np.savez_compressed(f,conditions=list(conditions),keys=np.asarray(keys),values=np.stack(paths))

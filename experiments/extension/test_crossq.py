"""Offline tests. Use the PQN training environment. No Atari samples or training jobs."""
from pathlib import Path
from types import SimpleNamespace, ModuleType
from unittest.mock import patch
import os
import sys
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
from crossq_atari import adapt_atari, loss_from_values, settings, BatchRenorm

root=Path(os.environ.get('PQN_ROOT', Path(__file__).resolve().parents[2]/'PQN'))/'purejaxql'
source=root/'pqn_atari.py'


class Frames:
    """A synthetic deterministic fixture with a separate sentinel for test envs."""
    def __init__(self, n):
        self.n=n
        self.action_space=SimpleNamespace(n=3)
        self.observation_space=SimpleNamespace(shape=(4,84,84))

    def obs(self,t):
        return (jnp.arange(self.n*4*84*84)+t).reshape(self.n,4,84,84).astype(jnp.uint8)

    def reset(self):
        return self.obs(0),jnp.int32(0)

    def step(self,t,action):
        rewards=jnp.where(jnp.arange(self.n)==self.n-1,7.,1.).astype(jnp.float32)
        return self.obs(t+1),t+1,rewards,jnp.zeros_like(action,dtype=bool),dict(returned_episode_returns=rewards)


def build():
    m=ModuleType('pqn_fixture')
    sys.modules[m.__name__]=m
    fake=SimpleNamespace(make=lambda name,num_envs,**kwargs:Frames(num_envs))
    wrapper=SimpleNamespace(JaxLogEnvPoolWrapper=lambda env:env)
    with patch.dict(sys.modules,{'envpool':fake,'purejaxql.utils.atari_wrapper':wrapper}):
        exec(compile(adapt_atari(source),str(source),'exec'),m.__dict__)
    return m


class CrossQTests(unittest.TestCase):
    def test_targets(self):
        # Different preferred actions. max(min(Q1,Q2))=4 whereas min(max(Q1),max(Q2))=8.
        x=jnp.array([[[1.,2.],[3.,4.],[9.,4.],[8.,9.]],
                     [[5.,6.],[7.,8.],[1.,8.],[8.,9.]]])
        def objective(v):
            return loss_from_values(v,jnp.array([1,0]),jnp.array([1.,2.]),jnp.array([False,True]),.5)[0]
        loss,g=jax.value_and_grad(objective)(x)
        np.testing.assert_allclose(loss,(1+1+9+25)/4)
        np.testing.assert_allclose(g[:,:2],[[[0,-.5],[.5,0]],[[0,1.5],[2.5,0]]])
        np.testing.assert_array_equal(g[:,2:],np.zeros((2,2,2)))

    def test_warmup_and_inference(self):
        layer=BatchRenorm(momentum=.99)
        x=jnp.array([[1.,2.],[3.,4.]])
        v=layer.init(jax.random.PRNGKey(4),x,use_running_average=True)
        v['batch_stats']['steps']=99999
        y,stats=layer.apply(v,x,use_running_average=False,mutable=['batch_stats'])
        np.testing.assert_allclose(y.mean(0),[0,0],atol=1e-5)
        self.assertEqual(int(stats['batch_stats']['steps']),100000)
        np.testing.assert_allclose(stats['batch_stats']['mean'],[.02,.03],atol=1e-6)
        v.update(stats)
        y2,s2=layer.apply(v,x,use_running_average=False,mutable=['batch_stats'])
        self.assertGreater(float(y2.mean()),1.)
        self.assertEqual(int(s2['batch_stats']['steps']),100001)
        y3=layer.apply(v,x,use_running_average=True)
        np.testing.assert_allclose(y3,(x-jnp.array([.02,.03]))/np.sqrt(1.001),rtol=1e-5)

    def config(self):
        c=OmegaConf.to_container(OmegaConf.load(root/'config/alg/pqn_atari.yaml'))
        c.update(SEED=0,NUM_SEEDS=1,WANDB_MODE='disabled',**settings())
        return c

    def test_budget(self):
        c=self.config()
        train=build().make_train(c)
        shapes=jax.eval_shape(train,jax.random.PRNGKey(0))
        self.assertEqual(shapes['metrics']['env_step'].shape,(12207,))
        self.assertEqual(c['NUM_UPDATES']*c['NUM_ENVS']*c['NUM_STEPS']*4,199999488)
        self.assertEqual(c['NUM_UPDATES']*c['NUM_EPOCHS']*c['NUM_MINIBATCHES'],781248)

    def test_synthetic_step(self):
        c=self.config()
        c.update(NUM_ENVS=2,TEST_ENVS=1,NUM_STEPS=2,NUM_MINIBATCHES=2,NUM_EPOCHS=1,
                 TOTAL_TIMESTEPS=4,TOTAL_TIMESTEPS_DECAY=4)
        result=jax.jit(build().make_train(c))(jax.random.PRNGKey(1))
        metrics=result['metrics']
        self.assertTrue(all(np.isfinite(x).all() for x in metrics.values()))
        self.assertEqual(float(metrics['returned_episode_returns'][0]),1.)
        self.assertEqual(float(metrics['test/returned_episode_returns'][0]),7.)
        state=result['runner_state'][0]
        self.assertEqual(int(state.grad_steps),2)
        self.assertEqual(set(state.params),{'critic_0','critic_1'})
        weights=[state.params[f'critic_{i}']['Dense_0']['kernel'] for i in range(2)]
        self.assertFalse(np.array_equal(*weights))
        for model in state.batch_stats.values():
            counts=[int(layer['steps']) for layer in model['CNN_0'].values()]
            self.assertEqual(counts,[2]*4)

if __name__=='__main__':
    unittest.main(verbosity=2)

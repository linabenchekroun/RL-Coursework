import ast, unittest, hashlib
import numpy as np
import jax, jax.numpy as j
from jax import random as r
import adapter, sampler as s

class Checks(unittest.TestCase):
    def test_original_and_test_lanes(self):
        path=adapter.ROOT/"purejaxql/pqn_atari.py"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),adapter.HASH['atari'])
        train=next(node for node in ast.parse(path.read_text()).body if getattr(node,'name','')=='make_train')
        compile(adapter.transform(ast.get_source_segment(path.read_text(),train),'atari'),'<atari>', 'exec')
        fn=next(node for node in train.body if getattr(node,'name','')=='eps_greedy_exploration')
        scope=dict(jax=jax,jnp=j)
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'<upstream>', 'exec'),scope)
        keys=r.split(r.PRNGKey(90),136)
        q=r.normal(r.PRNGKey(10),(136,6))
        eps=j.r_[j.linspace(0.,1.,128),j.zeros(8)]
        ref=jax.vmap(scope['eps_greedy_exploration'])(keys,q,eps)
        for m in range(4):
            a,mem,stats=s.sample(m,keys,q,eps,s.empty(128),128)
            np.testing.assert_array_equal(a[128:],ref[128:])
            if m==0:np.testing.assert_array_equal(a,ref)
            if m==1: left=mem[1]
            if m==3:np.testing.assert_array_equal(left,mem[1])

    def test_duration(self):
        mem=s.empty(2)
        for i in range(101):
            act,left,starts,exp=s.decide(1,float(i==0),j.zeros(2,int),mem,j.array([2,3]),j.ones(2)*.5,j.array([1,100]))
            np.testing.assert_array_equal(act,[2 if i==0 else 0,3 if i<100 else 0])
            mem=s.reset((act,left),j.array([False,False]))
            if i==31:
                cut=s.reset(mem,j.array([False,True]))
                self.assertEqual(int(cut[1][1]),0)
                self.assertEqual(int(mem[1][1]),68)

    def test_balance(self):
        keys=r.split(r.PRNGKey(828),4096)
        def counts(mask):
            return np.asarray(jax.jit(jax.vmap(lambda key:s.balanced(key,j.asarray(mask),6)))(keys))[:,mask]
        for k in (0,1,2,5,6,7,19):
            mask=np.arange(38)%2==1
            mask[2*k:]=False
            draws=counts(mask)
            freq=np.eye(6)[draws].sum(1)
            assert np.all((freq==k//6)|(freq==(k+5)//6))
            if k:np.testing.assert_allclose(np.eye(6)[draws].mean(0),1/6,atol=.03)

    def test_learner(self):
        import purejaxql.pqn_minatar as pqn
        cfg=adapter.config("minatar","Breakout-MinAtar",8,17)
        key=r.split(r.PRNGKey(17),1)[0]
        original=jax.jit(pqn.make_train(dict(cfg)))(key)
        trial=jax.jit(adapter.build('minatar',dict(cfg)))(key,j.int32(0))
        for k,v in original['metrics'].items():
            np.testing.assert_array_equal(v,trial['metrics'][k],err_msg=k)
        for a,b in zip(*[jax.tree_util.tree_leaves(t['runner_state'][0]) for t in (original,trial)]):
            np.testing.assert_array_equal(a,b)

if __name__=='__main__':unittest.main(verbosity=2)

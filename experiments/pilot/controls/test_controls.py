import unittest
import jax
import jax.numpy as j
import numpy as np
import sampler as s

class Controls(unittest.TestCase):
    def test_schedule(self):
        # Coin 0.2 lies between p(0.3)=0.119 and epsilon=0.3.
        for mode,start in [(1,False),(4,False),(5,True)]:
            a,left,b,_=s.decide(mode,.3,j.zeros(2,int),s.empty(2),j.array([1,2]),j.full(2,.2),j.array([1,100]))
            np.testing.assert_array_equal(b,[start]*2)
            np.testing.assert_array_equal(left,[0,99 if start else 0])

    def test_rollout_and_reset(self):
        for mode in (4,5):
            mem=s.empty(2)
            for t in range(101):
                candidate=j.full(2,1+t%2)
                a,left,_,_=s.decide(mode,float(t==0),j.zeros(2,int),mem,candidate,j.full(2,.2),j.array([1,100]))
                np.testing.assert_array_equal(a,[int(t==0), (1+t%2 if mode==4 else 1) if t<100 else 0])
                mem=(a,left)
                if t==31:
                    np.testing.assert_array_equal(left,[0,68])
                    np.testing.assert_array_equal(s.reset(mem,j.array([False,True]))[1],[0,0])

    def test_jit_sampling(self):
        n=128
        q=j.tile(j.arange(6.),(136,1))
        f=jax.jit(lambda mode,k,mem:s.sample(mode,k,q,j.full(136,.45),mem,n))
        keys=jax.random.split(jax.random.PRNGKey(77),136)
        a,m,b=f(1,keys,s.empty(n))
        x,l,c=f(4,keys,s.empty(n))
        np.testing.assert_array_equal(a,x)
        np.testing.assert_array_equal(m[1],l[1])
        active=(j.zeros(n,int),j.full(n,2))
        for mode in (4,5):
            y,mem,stats=f(mode,keys,active)
            np.testing.assert_array_equal(y[n:],j.full(8,5))
            expected=jax.vmap(lambda k:s.draw(k,6)[0])(keys[:n]) if mode==4 else active[0]
            np.testing.assert_array_equal(y[:n],expected)
            self.assertEqual(int(stats['changes']),int((expected!=0).sum()))
            self.assertEqual(int(stats['continuations']),n)
            self.assertEqual(int(stats['starts']),0)

if __name__=='__main__': unittest.main()

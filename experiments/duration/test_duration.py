import unittest
import numpy as np
from duration import configure, sampler
import jax.numpy as jnp
import jax

class DurationTests(unittest.TestCase):
    def test_laws(self):
        for law,expected in [('mu15',7.704),('mu25',1.800),('fixed3',3)]:
            cfg=configure(law)
            self.assertAlmostEqual(cfg['mean'],expected,delta=.01)
            mu=cfg['mean']
            p=.1/(mu*.9+.1)
            coins=jnp.array([p-.0001,p+.0001])
            _,_,start,_=sampler.decide(1,.1,jnp.zeros(2,int),sampler.empty(2),
                                      jnp.ones(2,int),coins,jnp.ones(2,int))
            np.testing.assert_array_equal(start,[True,False])
            if law=='fixed3':
                _,mem,stats=sampler.sample(1,jax.random.split(jax.random.PRNGKey(42),136),
                    jnp.zeros((136,3)),jnp.ones(136),sampler.empty(128),128)
                np.testing.assert_array_equal(mem[1],np.full(128,2))
                self.assertEqual(int(stats['duration_sum']),384)
if __name__=='__main__':
    unittest.main()

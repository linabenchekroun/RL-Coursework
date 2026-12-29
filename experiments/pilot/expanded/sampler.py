"""Action selection for the exploratory PQN comparison. No learner changes."""
import jax
import jax.numpy as jnp
import numpy as np

D = np.arange(1, 101, dtype=np.float64)
PROB = D ** -2 / (D ** -2).sum()
MU = float(PROB @ D)
CDF = np.cumsum(PROB)
CDF[-1] = 1.

def empty(n):
    z = jnp.zeros(n, jnp.int32)
    return z, z

def draw(key, actions):
    # Same key order, uniform and integer draws as upstream epsilon-greedy.
    a, u = jax.random.split(key)
    return jax.random.randint(a, (), 0, actions), jax.random.uniform(u, ())

def balanced(key, starts, actions):
    n = starts.size
    keys = jax.random.split(key, (n + actions - 1) // actions)
    blocks = jax.vmap(lambda k: jax.random.permutation(k, actions))(keys)
    ranks = jnp.maximum(0, jnp.cumsum(starts.astype(jnp.int32))-1)
    return blocks.reshape(-1)[ranks]

def decide(mode, eps, greedy, memory, candidate, coin, duration):
    prev, left = memory
    busy = left > 0
    calibrated = (mode == 1) | (mode == 3) | (mode == 4)
    p = jnp.where(calibrated, eps / (MU * (1-eps) + eps), eps)
    start = (~busy) & (coin < p)
    explore = start | busy
    # E4 redraws during the burst. E5 holds its action and starts at raw epsilon.
    continuation = jnp.where(mode == 4, candidate, prev)
    chosen = jnp.where(busy, continuation, jnp.where(start, candidate, greedy))
    remaining = jnp.where(start, duration - 1, jnp.maximum(0, left-1))
    return chosen, remaining, start, explore

def sample(mode, keys, q, eps, mem, n):
    a = q.shape[-1]
    greedy = jnp.argmax(q, axis=-1)
    independent, coin = jax.vmap(lambda k: draw(k,a))(keys[:n])
    e = eps[:n]
    # Fold in distinct labels. Leave learner, environment and greedy test keys untouched.
    persistent = (mode == 1) | (mode == 3) | (mode == 4) | (mode == 5)
    coord = (mode == 2) | (mode == 3)
    def durations(_):
        u = jax.random.uniform(jax.random.fold_in(keys[0], 2101),(n,))
        return jnp.searchsorted(jnp.asarray(CDF,dtype=u.dtype), u, side="right")+1
    dur = jax.lax.cond(persistent,durations,lambda _: jnp.ones(n,jnp.int32),None)
    raw, remaining, starts, explore = decide(mode,e,greedy[:n],mem,independent,coin,dur)
    # A lone start uses the very same action as independent exploration.
    k = starts.sum()
    def coordinate(_):
        candidates = balanced(jax.random.fold_in(keys[0],2102),starts,a)
        return jnp.where(starts,candidates,raw)
    act = jax.lax.cond(coord & (k>=2), coordinate, lambda _:raw, None)
    counts = jnp.bincount(act, weights=starts.astype(jnp.int32), length=a)
    distinct = (counts>0).sum()
    # Histograms are reduced across each rollout before returning to the host.
    busy = mem[1] > 0
    stats = dict(continuations=busy.sum(), changes=(busy & (act != mem[0])).sum(),
                 starts=k, exploratory=explore.sum(), different=(act!=greedy[:n]).sum(),
                 multi=(k>=2).astype(jnp.int32), distinct=distinct,
                 duration_sum=jnp.where(starts,dur,0).sum(), target=e[0],
                 collisions=(counts*(counts-1)).sum()//2,
                 pairs=k*(k-1)//2, possible=jnp.minimum(k,a))
    return jnp.concatenate([act,greedy[n:]]), (act,remaining), stats

def reset(memory, done):
    return tuple(jnp.where(done,0,x) for x in memory)


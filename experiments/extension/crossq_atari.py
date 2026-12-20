"""Figure 6a adaptation, based on adityab/CrossQ sbx/sac/sac.py and PQN.
See CROSSQ_LICENSE for the MIT notice. This module never edits the upstream source.
"""
import hashlib
from pathlib import Path
import jax
import jax.numpy as jnp
import flax.linen as nn
from crossq_renorm import BatchRenorm

REVISION = 'a318a266679bec3f9d93c44e029860a6da077c89'
PQN_SHA = '2d8016ea6e607e1683c4e7e48fd5f20a0aba1483cf173dbedae65a6d384773ce'
METHOD = 'crossq_atari_twin_brn_v1'


def settings():
    return dict(NORM_TYPE='batch_renorm', LAMBDA=0., METHOD=METHOD,
                CRITICS=2, BRN_WARMUP=100000, BRN_MOMENTUM=.99,
                BRN_EPSILON=.001, CROSSQ_REVISION=REVISION,
                ACTION_RULE='argmax_min', JOINT_BATCH=True,
                MODULE_HASHES={f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                               for f in (Path(__file__), Path(__file__).with_name('crossq_renorm.py'))})


def loss_from_values(values, actions, rewards, done, gamma):
    """Input axes are critic, joint batch, action. Both critics score the same next action."""
    current, future = jnp.split(values, 2, axis=1)
    if values.shape[0] != 2 or current.shape[1] != actions.shape[0]:
        raise ValueError('Expected two critics and paired transitions')
    # Discrete counterpart of CrossQ's minimum for a shared next action.
    conservative = jnp.min(future, axis=0)
    target = jax.lax.stop_gradient(rewards + gamma * (1 - done) * conservative.max(axis=-1))
    taken = jnp.take_along_axis(current, actions[None, :, None], axis=2).squeeze(2)
    loss = .5 * jnp.square(taken - target[None, :]).mean(axis=1).sum()
    return loss, taken


def twin_class(single_critic):
    class TwinCritic(nn.Module):
        action_dim: int
        norm_type: str
        norm_input: bool = False

        @nn.compact
        def __call__(self, x, train):
            qs = jnp.stack([
                single_critic(self.action_dim, self.norm_type, self.norm_input,
                              name=f'critic_{i}')(x, train) for i in range(2)
            ])
            return qs if train else qs.min(axis=0)
    return TwinCritic


def adapt_atari(path):
    """Keep the baseline rollout, CNN, optimiser, test split and counters."""
    src = Path(path).read_bytes()
    if hashlib.sha256(src).hexdigest() != PQN_SHA:
        raise ValueError('Expected PQN 47af6d7 Atari implementation')
    text = src.decode()

    def replace_once(old, new):
        nonlocal text
        if text.count(old)!=1:
            raise ValueError('Atari adapter anchor changed: '+old[:65])
        text = text.replace(old,new)

    def replace_block(first, end, new):
        i = text.index(first)
        j = text.index(end,i)
        replace_once(text[i:j],new)

    replace_once('import envpool', 'import envpool\nfrom crossq_atari import BatchRenorm, twin_class, loss_from_values')
    replace_once('elif self.norm_type == "batch_norm":', '''elif self.norm_type == "batch_renorm":
            normalize = lambda x: BatchRenorm(use_running_average=not train, momentum=.99)(x)
        elif self.norm_type == "batch_norm":''')
    replace_once('        network = QNetwork(', '        network = twin_class(QNetwork)(')
    # One-step targets come from the joint forward pass, so no precomputed lambda targets.
    replace_block('            last_q = network.apply(', '            # NETWORKS UPDATE', '')
    replace_block('                def _learn_phase(carry, minibatch_and_target):',
                  '                    (loss, (updates, qvals)), grads =', '''                def _learn_phase(carry, minibatch):
                    train_state, rng = carry

                    def _loss_fn(params):
                        values, updates = network.apply(
                            {"params": params, "batch_stats": train_state.batch_stats},
                            jnp.concatenate((minibatch.obs, minibatch.next_obs), axis=0),
                            train=True, mutable=["batch_stats"])
                        loss, chosen = loss_from_values(values, minibatch.action,
                                                        minibatch.reward, minibatch.done,
                                                        config["GAMMA"])
                        return loss, (updates, chosen)

''')
    replace_block('                targets = jax.tree_util.tree_map(', '                rng, _rng = jax.random.split(rng)', '')
    replace_once('_learn_phase, (train_state, rng), (minibatches, targets)',
                 '_learn_phase, (train_state, rng), minibatches')
    compile(text,str(path),'exec')
    return text

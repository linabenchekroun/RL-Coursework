"""Apply JaxMARL 0.0.7 observation API adapters to the affected jobs only."""
import sys, runpy, hashlib, types
from pathlib import Path
import json
from jaxmarl.environments.overcooked import Overcooked
original=Overcooked.observation_space
Overcooked.observation_space=lambda self,agent=None:original(self)
# The installed Hanabi uses Discrete(obs_size). The actor and critic use that same observation.
source=Path('vendor/hanabi_mappo.py').read_text()
expected=json.loads(Path('sources.json').read_text())['hanabi_mappo']['adapted_sha256']
if hashlib.sha256(source.encode()).hexdigest()!=expected:raise ValueError('MAPPO source mismatch')
source=source.replace('env.observation_space(env.agents[0]).shape,','env.observation_space(env.agents[0]).n,')
source=source.replace('jnp.zeros((658,))','jnp.zeros((env.observation_space(env.agents[0]).n,))')
module=types.ModuleType('hanabi_mappo')
module.__file__=str(Path('vendor/hanabi_mappo.py').resolve())
sys.modules[module.__name__]=module
exec(compile(source,module.__file__,'exec'),module.__dict__)
runpy.run_path('main_run.py',run_name='__main__')

import runpy
import sys
from pathlib import Path

from common import state

stage, script, *argv = sys.argv[1:]
sys.argv = [script, *argv]
try:
    runpy.run_path(str(Path(__file__).parent / script), run_name='__main__')
except BaseException as e:
    state(stage, 'failed', 'job_exception', error=f'{type(e).__name__}: {e}')
    raise

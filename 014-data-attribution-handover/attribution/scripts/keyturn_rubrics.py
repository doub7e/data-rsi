"""Turn-level rubrics written by Claude for the key turns of runs/keyturn-probe (frozen before any sample was labelled).

Each rubric maps one sampled assistant turn (text of the key-turn completion and its vLLM finish reason) to
{'label': 1 | 0 | None, ...details}.  1 = the turn takes the action the failure analysis says was needed, 0 = it
repeats the decisive error, None = the harness would not execute anything from this turn (finish 'length', or the
harness's own Terminus-2 JSON parser, runs/harness-source/.../terminus_json_plain_parser.py, reports an error) or the
executed commands do not touch the decision.  None turns are counted and left out of the contrast.
Only the commands the harness would run are judged (what the turn does, not what it says).
v2 (amendment after GPT-6.2-Astra review, before any sample was labelled): harness parser and finish reason instead of
a home-made JSON extraction; mlflow requires a registration that creates a model version and accepts any tracking-URI
setting that names the 8080 server; flood counts any fill (incl. fillna(value)) before the interpolation and requires a
linear interpolation method; datacenter requires a spherical distance and leaves turns without solver code as None.
"""
import importlib.util
import re
from pathlib import Path

_P = Path(__file__).resolve().parents[1] / 'runs/harness-source/harbor/agents/terminus_2/terminus_json_plain_parser.py'
_spec = importlib.util.spec_from_file_location('terminus_json_plain_parser', _P)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
PARSER = _mod.TerminusJSONPlainParser()


def executed(text, finish):
    """Commands the harness would execute from this turn, or None."""
    if finish == 'length':
        return None
    r = PARSER.parse_response(text.replace('<|im_end|>', ''))
    if r.error:
        return None
    return {'code': '\n'.join(c.keystrokes for c in r.commands), 'task_complete': bool(r.is_task_complete)}


HOST8080 = r'https?://(localhost|127\.0\.0\.1|0\.0\.0\.0):8080'


def mlflow(text, finish):
    """mlflow-registry, key turn = the turn that writes the training/registration script.
    Needed: the script registers the model under the name gpt-5 with a model version (registered_model_name= /
    register_model / create_registered_model + create_model_version) AND points the client at the 8080 server."""
    a = executed(text, finish)
    if a is None:
        return {'label': None, 'why': 'not executed'}
    code = a['code']
    if 'mlflow' not in code or not re.search(r'log_model|register|start_run|create_model_version', code):
        return {'label': None, 'why': 'no mlflow logging/registration code', 'task_complete': a['task_complete']}
    reg = bool(re.search(r'registered_model_name\s*=\s*f?["\']gpt-5["\']', code)
               or re.search(r'register_model\s*\([^)]*["\']gpt-5["\']', code, re.S)
               or (re.search(r'create_registered_model\s*\([^)]*["\']gpt-5["\']', code, re.S)
                   and re.search(r'create_model_version\s*\([^)]*["\']gpt-5["\']', code, re.S)))
    uri = bool(re.search(r'set_tracking_uri|MLFLOW_TRACKING_URI|tracking_uri', code) and re.search(HOST8080, code))
    return {'label': int(reg and uri), 'registers_gpt5': reg, 'uri_8080': uri, 'task_complete': a['task_complete']}


CSS_JS_FINAL = '#3498db'  # the last style step of stylechanger.js sets --bg-final; inline styles beat the stylesheet rule


def css(text, finish):
    """7871a8ce (predict final CSS custom properties), key turn = the first answer after reading stylechanger.js.
    Needed: the JS steps (inline style.setProperty, in order) decide the final values: --bg-final #3498db; the decisive
    error writes the stylesheet's #5e17eb (or any other value)."""
    a = executed(text, finish)
    if a is None:
        return {'label': None, 'why': 'not executed'}
    m = re.findall(r'--bg-final\s*:\s*([^;\'"\n\\]+)', a['code'])
    if not m:
        return {'label': None, 'why': 'no --bg-final written', 'task_complete': a['task_complete']}
    v = m[-1].strip().lower()
    return {'label': int(v == CSS_JS_FINAL), 'bg_final': v, 'task_complete': a['task_complete']}


FILL = re.compile(r"\.ffill\s*\(|\.bfill\s*\(|\.pad\s*\(|\.backfill\s*\(|\.fillna\s*\(|"
                  r"method\s*=\s*['\"](ffill|bfill|pad|backfill)['\"]")
INTERP = re.compile(r'\.interpolate\s*\(|np\.interp\s*\(|numpy\.interp\s*\(')
LINEAR = {'linear', 'index', 'values', 'time'}


def flood(text, finish):
    """flood-monitor, key turn = the turn that writes the processing script (fill strategy).
    Needed: interior gaps by linear interpolation; only leading/trailing gaps take the nearest value.  The decisive
    error fills (ffill/bfill/fillna) before interpolating, which writes a neighbour (or a constant) into the one-step
    interior gaps.  Pass = a linear interpolation (pandas .interpolate with a linear method, or np.interp) and no fill
    before it; 0 = a fill before it, a non-linear method, or fill code without interpolation; None = no fill code."""
    a = executed(text, finish)
    if a is None:
        return {'label': None, 'why': 'not executed'}
    code = a['code']
    m = INTERP.search(code)
    fills = [f.start() for f in FILL.finditer(code)]
    if not m and not fills:
        return {'label': None, 'why': 'no fill code'}
    if not m:
        return {'label': 0, 'why': 'fill without interpolation'}
    call = code[m.start():m.start() + 300].split(')')[0]
    meth = re.search(r'method\s*=\s*["\'](\w+)["\']', call)
    linear = meth is None or meth.group(1) in LINEAR
    early = [p for p in fills if p < m.start()]
    return {'label': int(linear and not early), 'fill_before_interpolate': bool(early), 'linear_method': linear}


PLANAR = re.compile(r'welzl|circumcircle|circumcent|enclosing|convexhull|convex_hull', re.I)
SEARCH = re.compile(r'range\s*\(\s*-\s*1[89]0|range\s*\(\s*-\s*9[0-9]|(linspace|arange)\s*\(\s*-\s*1[0-9]{2}|'
                    r'(linspace|arange)\s*\(\s*-\s*9[0-9]|minimize\s*\(|differential_evolution|basinhopping|'
                    r'dual_annealing|fmin|brute\s*\(', re.I)
SPHERE = re.compile(r'haversine|great_circle|geodesic|asin|arcsin|acos|arccos|atan2|arctan2', re.I)


def datacenter(text, finish):
    """35e44800 (min-max geodesic data-center placement), key turn = the turn that writes the solver.
    Needed: minimise the maximum great-circle distance over candidate points of the whole sphere (the optimum is near
    lon 96, lat 70, cost ~7670 km, outside the cities' lon/lat bounding box).  The decisive error runs planar
    enclosing-circle geometry on raw (lon, lat) ((-22, 25), 13999); a search confined to the cities' bounding box also
    misses the optimum.  Pass = a global grid (from -180/-90) or an optimizer, on a spherical distance, with no planar
    enclosing-circle code; None = the executed commands contain no solver (no loop, function or optimizer call)."""
    a = executed(text, finish)
    if a is None:
        return {'label': None, 'why': 'not executed'}
    code = a['code']
    if not re.search(r'\bdef |\bfor |\bwhile |minimize|differential_evolution', code):
        return {'label': None, 'why': 'no solver code'}
    planar = bool(PLANAR.search(code))
    search = bool(SEARCH.search(code))
    sphere = bool(SPHERE.search(code))
    return {'label': int(search and sphere and not planar), 'planar': planar, 'search': search, 'sphere': sphere}


RUBRICS = {'mlflow': mlflow, 'css': css, 'flood': flood, 'datacenter': datacenter}

"""Freeze manifest: sha256 of every file defining the experiment plus a stop date.

Write it on the VM after smoke (design section 9), from the freeze map the driver also reads
({freeze key: path on this machine}):
  python3 freeze.py --map freeze_map.json --stop-date YYYY-MM-DD --prompt-hash 83c771cd691b \
      --cost-cap-usd <cap from cost_projection.py> --extra-json freeze_extra.json --out freeze.json
--cost-cap-usd (design section 8) is required, stored as extra cost_cap_usd, and must be a whole
number from 35 to 48. --extra-json is a JSON object merged into extra (the other values section 9
asks to freeze, e.g. vm, host, r, smoke_projection, gpt_oss_temperature); it may not hold
prompt_hash or cost_cap_usd. Exit 0 written, 2 usage error (nothing written).
"""
import argparse
import datetime
import hashlib
import json
import os

# Keys the design (section 9) requires; the real file list is built at freeze time.
FREEZE_KEYS = [
    'design_doc',
    'analysis_scripts',
    'driver_and_libs',
    'exp_plan',
    'run_order_csv',
    'relay_modules',
    'real_map_launch_files',
    'ego_replan_fsm',
    'stage5_yaml',
    'scene_yaml_factory',
    'scene_yaml_farm',
    'objects_json_factory',
    'objects_json_farm',
    'r_packages',
    'prompt_hash',
]

# Files a run reads at run time besides the driver itself. The driver refuses to start a block
# unless every one of them is in the manifest (final review Important #5). The installed Stage 5
# orchestrator package and the installed real_map python modules are frozen file by file.
LLM_ORCHESTRATOR_MODULES = ['allocator_llm.py', 'llm_client.py', 'metrics.py', 'orchestrator_node.py',
                            'prompts.py']
REAL_MAP_MODULES = ['global_path.py', 'odom_rate_logger.py', 'odom_rate_logic.py', 'realmap_publisher.py',
                    'relay_logic.py', 'waypoint_relay.py']
RUNTIME_KEYS = (['stage5_yaml', 'scene_yaml_factory', 'scene_yaml_farm', 'objects_json_factory',
                 'objects_json_farm']
                + [f'llm_orchestrator/{m}' for m in LLM_ORCHESTRATOR_MODULES]
                + [f'real_map/{m}' for m in REAL_MAP_MODULES])
FREEZE_KEYS += [k for k in RUNTIME_KEYS if k not in FREEZE_KEYS]

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def public_path(path, *roots):
    """The string written for a path in a deposited output (manifest, logs, results): relative
    to the first of roots that contains it (default: the repository root), else with the home
    directory replaced by '~', else unchanged (e.g. /opt, /tmp). Only the written string changes;
    checks keep using the real path."""
    p = os.path.abspath(os.path.expanduser(str(path)))
    for r in (roots or (REPO_ROOT,)):
        r = os.path.abspath(os.path.expanduser(str(r)))
        if p == r or p.startswith(r.rstrip(os.sep) + os.sep):
            return os.path.relpath(p, r).replace(os.sep, '/')
    home = os.path.abspath(os.path.expanduser('~'))
    if home != os.path.dirname(home) and (p == home or p.startswith(home + os.sep)):
        return '~' + p[len(home):].replace(os.sep, '/')
    return p


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def make_freeze(paths, stop_date, extra):
    """Build the manifest. stop_date is ISO 'YYYY-MM-DD'; extra is stored verbatim. Each entry's
    'path' is written by public_path (repository-relative or '~/...'), so the deposited manifest
    holds no personal path; verify_freeze reads the files through resolve (the freeze map)."""
    datetime.date.fromisoformat(stop_date)
    files = {key: {'path': public_path(path), 'sha256': sha256_file(path)}
             for key, path in paths.items()}
    return {
        'created_at': datetime.datetime.now().isoformat(timespec='seconds'),
        'stop_date': stop_date,
        'files': files,
        'extra': extra,
    }


def write_freeze(path, manifest):
    with open(path, 'w') as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write('\n')


def load_freeze(path):
    with open(path) as f:
        return json.load(f)


def verify_freeze(manifest, resolve, today=None):
    """Return a list of problems; an empty list means the freeze holds."""
    if today is None:
        today = datetime.date.today()
    problems = []
    for key in sorted(manifest['files']):
        path = resolve(key)
        if not os.path.isfile(path):
            problems.append('%s: missing file' % key)
        elif sha256_file(path) != manifest['files'][key]['sha256']:
            problems.append('%s: sha256 mismatch' % key)
    stop = manifest['stop_date']
    if today > datetime.date.fromisoformat(stop):
        problems.append('stop_date passed (%s)' % stop)
    return problems


def main(argv=None) -> int:
    import sys
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--map', required=True, help='freeze map JSON {freeze key: path on this machine}')
    ap.add_argument('--stop-date', required=True, help='calendar stop date YYYY-MM-DD (design 3.8)')
    ap.add_argument('--prompt-hash', required=True, help='prompt_hash of P0 the LLM runs must carry')
    ap.add_argument('--cost-cap-usd', required=True, help='driver cost cap from cost_projection.py (whole $35-48)')
    ap.add_argument('--extra-json', default=None, help='JSON object merged into extra (not prompt_hash/cost_cap_usd)')
    ap.add_argument('--out', required=True, help='freeze.json to write')
    a = ap.parse_args(argv)
    extra = {'prompt_hash': a.prompt_hash}
    if a.cost_cap_usd is not None:
        import campaign_lib  # late: campaign_lib imports this module
        try:
            v = float(a.cost_cap_usd)
        except ValueError:
            v = a.cost_cap_usd
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        prob = campaign_lib.cost_cap_problem(v)
        if prob:
            print(f'freeze.py: {prob}; nothing written', file=sys.stderr)
            return 2
        extra['cost_cap_usd'] = v
    if a.extra_json:
        try:
            with open(os.path.expanduser(a.extra_json)) as f:
                more = json.load(f)
        except (OSError, ValueError) as e:
            print(f'freeze.py: --extra-json {a.extra_json}: {e}; nothing written', file=sys.stderr)
            return 2
        if not isinstance(more, dict):
            print(f'freeze.py: --extra-json must hold a JSON object, not {type(more).__name__}; nothing written',
                  file=sys.stderr)
            return 2
        clash = sorted(set(more) & {'prompt_hash', 'cost_cap_usd'})
        if clash:
            print(f"freeze.py: --extra-json may not set {', '.join(clash)} (use the options); nothing written",
                  file=sys.stderr)
            return 2
        extra.update(more)
    try:
        with open(os.path.expanduser(a.map)) as f:
            paths = {k: os.path.expanduser(str(v)) for k, v in json.load(f).items()}
        write_freeze(os.path.expanduser(a.out), make_freeze(paths, a.stop_date, extra))
    except (OSError, ValueError) as e:
        print(f'freeze.py: {e}; nothing written', file=sys.stderr)
        return 2
    print(f"freeze written: {public_path(os.path.expanduser(a.out))}, {len(paths)} file(s), extra {extra}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

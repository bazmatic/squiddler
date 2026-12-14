"""Package a Flocker checkpoint only after its paired deployment evaluation passes."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def promote(run, output, accept_without_gate=False, flee=False, hunt=None):
    """`flee`: a flocker_flee run, which must have trained beside `hunt` (the shipped hunting brain): in the game the
    two share each bird's switch, so a flee brain trained beside another hunting brain is refused."""
    from learning.adapters.flocker import load_policy
    from learning.adapters.flocker_replay import open_environment
    run,output = Path(run),Path(output)
    if flee and accept_without_gate:
        raise ValueError('--accept-without-gate does not apply to --flee: a flee run has no deployment gate')
    report = json.loads((run/'evaluation.json').read_text())
    if not flee and report.get('deployment',{}).get('passed') is not True and not accept_without_gate:
        raise ValueError('Flocker checkpoint has not passed the deployment gate')
    source = run/'best.npz'
    if sha256(source) != report.get('checkpoint_sha256'):
        raise ValueError('best.npz differs from the evaluated checkpoint')
    if flee:
        from learning.adapters.flocker_flee_scenario import HUNT_BRAIN
        hunt = Path(hunt or HUNT_BRAIN)
        recorded = json.loads((run/'config.json').read_text())['manifest'].get('hunt_sha256')
        if recorded != sha256(hunt):
            raise ValueError(f'the flee run trained beside a different hunting brain than {hunt}; '
                             'retrain it from the shipped flocker.npz before packaging')
    else:
        manifest = json.loads((run/'config.json').read_text())['manifest']
        import enemy_kinds
        if manifest['creature']['tuning']['size'] != enemy_kinds.kind('flocker').tuning['size']:
            raise ValueError('checkpoint was evaluated at a different Flocker body size; reevaluate before packaging')
        env = open_environment(run,manifest)
        env.close()
    load_policy(source)
    output.parent.mkdir(parents=True,exist_ok=True)
    temp = output.with_name(output.name+'.tmp')
    try:
        shutil.copyfile(source,temp)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--flee',action='store_true',
                        help='package a flocker_flee run to flocker_flee.npz: its checkpoint hash and the shipped '
                             'flocker.npz it trained beside are checked')
    parser.add_argument('--out',type=Path,default=None)
    parser.add_argument('--accept-without-gate',action='store_true',
                        help='ship a checkpoint whose deployment gate failed; the evaluated checkpoint hash is still '
                             'enforced (not with --flee)')
    args = parser.parse_args()
    if args.flee and args.accept_without_gate:
        parser.error('--accept-without-gate does not apply to --flee: a flee run has no deployment gate')
    out = args.out or Path(__file__).resolve().parents[1]/'assets/neural'/('flocker_flee.npz' if args.flee else 'flocker.npz')
    print(promote(args.run,out,args.accept_without_gate,args.flee))


if __name__=='__main__':
    main()

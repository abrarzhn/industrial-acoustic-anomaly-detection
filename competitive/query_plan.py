"""Resolve hash-verified inference inputs for one sealed research candidate."""
import argparse
import json
import re
from pathlib import Path

from competitive.policy import policy_guard
from anomaly_detection.splits import sha_file


def resolve_case(root, reference):
    family = reference['family']
    if family == 'tfstgram':
        name = reference['case']
        fixed = re.fullmatch(r'(.+)_epoch(\d{3})_(ema|online|onlinebn)', name)
        nominated = re.fullmatch(r'(.+)_normal_best_(ema|online|onlinebn)', name)
        if fixed:
            folder = root/'runs'/fixed[1]
            options = [folder/f'epoch_{fixed[2]}.pt']
            if fixed[2] == '300':
                options.append(folder/'last.pt')
        elif nominated:
            options = [root/'runs'/nominated[1]/'normal_best.pt']
        else:
            raise ValueError('Unrecognized TFSTgram checkpoint case: '+name)
        source = root/'training_0b3ae87/competitive/backbone.py'
        checkpoint = next((path for path in options if path.is_file() and
                           sha_file(path) == reference['checkpoint_sha256']), None)
        if checkpoint is None or sha_file(source) != reference['backbone_source_sha256']:
            raise ValueError('Changed trained TFSTgram component: '+name)
        return ['--checkpoint', str(checkpoint), '--backbone-source', str(source)]
    if family.startswith('team_adapted_'):
        trained = reference['training_provenance']
        kind = trained['kind']
        variant = trained['variant']
        name = '_'.join(trained[k] for k in ('kind', 'variant', 'scope', 'mode'))
        if trained.get('objective', 'arcface') != 'arcface':
            name += '_'+trained['objective']
        if trained['seed'] != 42:
            name += f"_seed{trained['seed']}"
        filename = 'normal_best.pt'
        if reference['weights'] == 'fixed_training_rung':
            filename = f"step_{reference['selected_step']:06d}.pt"
        checkpoint = root/'runs'/name/filename
        external = root/'external/transformers'/(kind if variant == 'pretrain' else kind+'_'+variant)
        if sha_file(checkpoint) != reference['checkpoint_sha256']:
            raise ValueError('Changed adapted checkpoint')
        return ['--checkpoint', str(checkpoint), '--external', str(external)]
    if family in ('published_beats', 'published_eat') and 'window_context' not in reference:
        kind = family.removeprefix('published_')
        variant = reference['provenance'].get('variant', 'pretrain')
        external = root/'external/transformers'/(kind if variant == 'pretrain' else kind+'_'+variant)
        result = ['--external', str(external)]
        if 'batch' not in reference:
            if kind == 'beats' and reference['case'] == 'beats_frozen_all':
                # Preserved run_pretrained.sh and first logged batch verify this size.
                result.extend(['--historical-batch', '16'])
            else:
                raise ValueError('Historical extractor batch size needs verification')
        return result
    raise ValueError('Query adapter not implemented for '+family)


def run(args):
    metadata = json.loads((args.pool/'metadata.json').read_text())
    policy = json.loads(args.policy.read_text())
    policy_guard(policy, args.pool, metadata)
    groups = {}
    other = []
    for typ, choice in policy['policy'].items():
        for component in choice['candidates']:
            if not {'feature_source', 'context', 'bank'} <= set(component):
                other.append(dict(type=typ, candidate=component['name']))
                continue
            folder = Path(component['feature_source'])
            if folder not in groups:
                source_meta = json.loads((folder/'metadata.json').read_text())
                groups[folder] = dict(cache=folder, source=source_meta, types=set(), keys=set())
            job = groups[folder]
            job['types'].add(typ)
            context = component['context']
            if component['scorer'] == 'nll' and context == 'features':
                key = 'nll'
            else:
                keys = job['source'].get('feature_keys', ['features', 'nll'])
                key = context+'_std' if context not in keys and context+'_std' in keys else context
            job['keys'].add(key)
    records = []
    shared = {}
    for folder, description in groups.items():
        options = resolve_case(args.server_root.resolve(), description['source'])
        source = description['source']
        views = sorted(description['keys'])
        machines = sorted(description['types'])
        record = dict(cache=str(folder), case=folder.name, scope=machines, views=views,
                      options=options, checkpoint_sha256=source['checkpoint_sha256'],
                      source_metadata_sha256=sha_file(folder/'metadata.json'), aliases=[])
        key = (source['family'], source['checkpoint_sha256'], tuple(source['allowed']),
               source.get('weights') if source['family']=='tfstgram' else None,
               source.get('batch'), tuple(options))
        if key not in shared:
            shared[key] = record
            records.append(record)
        else:
            primary = shared[key]
            primary['views'] = sorted(set(primary['views']) | set(views))
            primary['scope'] = sorted(set(primary['scope']) | set(machines))
            primary['aliases'].append({key: record[key] for key in ('cache', 'case', 'source_metadata_sha256')})
    result = dict(policy_sha256=sha_file(args.policy), query_inputs_opened=False,
                  modern_encoders=records, separately_attested_branches=other)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(dict(modern_encoders=len(records), separately_attested_branches=len(other))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pool', 'policy', 'server-root', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(parser.parse_args())

"""Build a self-contained, offline replay from the local lesson evidence."""
import json
from pathlib import Path
from studio import _render_studio
from train import digest
import tokenlog

ROOT = Path(__file__).resolve().parent


def build():
    report = json.loads((ROOT/'results/lesson.json').read_text(encoding='utf8'))
    events = report['events']
    if (report['format'] != 'astra-classroom-v2' or not events or
            report.get('adaptive', False) or report['streak'] != 2 or
            [r['sec'] for r in events] != sorted(r['sec'] for r in events) or
            report['audit_correct'] != sum(r['right'] for r in report['audit']) or
            report['final_correct'] != sum(r['right'] for r in report['final']) or
            [e['patch'] for e in events if e['phase'] == 'teach'] !=
            [g['patch'] for g in report['groups'] if g['patch']]):
        raise ValueError('Inconsistent classroom evidence')
    follow = json.loads((ROOT/'results/graduate.json').read_text(encoding='utf8'))
    retired = [r['q'] for r in report['audit'] if not r['right']]
    later = follow['audit']
    original = {r['q'] for r in report['audit'] + follow['final']}
    if (follow['format'] != 'astra-retired-demo-v1' or not follow['adaptive'] or
            follow['prior_sha256'] != digest(report) or follow['parent_sha256'] != report['parent_sha256'] or
            follow['prior_chain'] != [g['patch'] for g in report['groups']] or
            follow['status'] != 'practice_passed' or
            [q['q'] for q in follow['queue']] != retired or len(retired) != 4 or
            [q['needed_edit'] for q in follow['queue']] != [True, True, True, False] or
            [g['questions'] for g in follow['groups']] != [[q] for q in retired[:3]] or
            not all(len(q['observed']) == 1 and q['observed'][0]['unassisted']
                    and q['state'] == 'reinforced' for q in follow['queue']) or
            len(follow['final']) != follow['final_correct'] or
            [r['q'] for r in follow['final']] != [r['q'] for r in report['final']] + retired +
                [q['observed'][0]['q'] for q in follow['queue']] or
            sum(r['right'] for r in follow['final']) != 22 or
            follow['total_touches'] != 6 or follow['net_weights'] != 5 or
            {p['b'] for p in follow['net_patch']} != {12, 20} or
            len({r['q'] for r in later} - original) != 8 or len(later) != 8 or
            not (sum(r['right'] for r in later) == follow['audit_correct'] == 5) or
            later[7]['right'] or later[7]['text'].strip() != 'Pancreatic duct enters duodenum.' or
            [e['patch'] for e in follow['events'] if e['phase'] == 'teach'] !=
            [g['patch'] for g in follow['groups'] if g['patch']]):
        raise ValueError('Next-round evidence changed. Review the interpretation before publishing.')
    # Down-projection matrices in the pinned Qwen3.5-0.8B text decoder.
    shape = dict(total=24, rows=1024, cols=3584)
    for lesson in (report, follow):
        for event in lesson['events']:
            for p in event.get('patch', []):
                if not (0 <= p['b'] < shape['total'] and 0 <= p['row'] < shape['rows']
                        and 0 <= p['col'] < shape['cols']
                        and p['row'] * shape['cols'] + p['col'] == p['index']):
                    raise ValueError('A recorded weight does not fit the reference decoder')
    # Keep the recorded reports byte-for-byte reproducible on export. The
    # separate piece table covers practice targets from the first round only.
    examples = json.loads((ROOT/'results/token-example.json').read_text(encoding='utf8'))
    expected = {(i,b['q']): (g['patch'],b,a)
                for i,g in enumerate(report['groups']) if len(g['patch']) == 1
                for b,a in zip(g['before'],g['after'],strict=True)
                if b['cid'] in ('initial','practice','contrast') and b['tokens'] != a['tokens']}
    for item in examples:
        patch,b,a = expected.pop((item['group_index'],item['q']))
        if (item['role'] != 'target' or item['patch'] != patch or
                item['grade'] != ('pass' if a['right'] else 'miss') or
                item['spans'] != tokenlog.spans(b['tokens'],a['tokens']) or
                any(item[k] != v for k,v in shape.items()) or
                any(row['q'] != item['q'] or row['text'] != item[key] or
                    row['tokens'] != item[key+'_ids'] or row['stop'] != item[key+'_stop'] or
                    len(row['tokens']) != len(item[key+'_pieces']) or
                    ''.join(item[key+'_pieces']) != row['text']
                    for key,row in [('before',b),('after',a)])):
            raise ValueError('Inconsistent recorded token example')
    if expected:
        raise ValueError('Missing recorded token examples')
    data = dict(mode='recorded', title=report['title'], threads=report['threads'], tokenExamples=examples,
                model='Qwen3.5-0.8B', shape=shape, report=report, follow=follow)
    path = ROOT/'ART-Astra-v2.html'
    path.write_text(_render_studio(ROOT, data), encoding='utf8')
    print(path.name, len(events), 'pilot events and', len(follow['events']), 'next-round events')


if __name__ == '__main__':
    build()

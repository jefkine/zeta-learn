"""Helper (not a test): best minimum new / best minimum base over min_ms for a directory of benchmark JSON files."""
import json, glob, sys, collections

d = sys.argv[1]
mins = collections.defaultdict(lambda: {'base': [], 'new': []})
for f in glob.glob(d + '/*.json'):
    parts = f.split('/')[-1][:-5].split('-')
    kind, which = parts[0], parts[1]
    for r in json.load(open(f))['results']:
        key = r['model'] if kind == 'cnn' else kind + ':' + r['model']
        mins[key][which].append(r['min_ms'])
for k, v in sorted(mins.items()):
    b = min(v['base'])
    n = min(v['new'])
    flag = '  OVER LIMIT' if 1.05 < n / b else ''
    print('%-24s base %.3f new %.3f ratio %.4f (rounds %d/%d)%s' % (k, b, n, n / b, len(v['base']), len(v['new']), flag))

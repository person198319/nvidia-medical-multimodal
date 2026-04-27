import json, re

with open('/mnt/e/claude/nvidia-medical-stack/data/splits/fl_splits.json') as f:
    data = json.load(f)

def win2linux(p):
    # Replace backslashes with forward slashes
    p = p.replace('\\', '/')
    # E:/claude/... -> /mnt/e/claude/...
    p = re.sub(r'^([A-Za-z]):', lambda m: '/mnt/' + m.group(1).lower(), p)
    return p

for site in data:
    for split in ['train', 'val']:
        for item in data[site][split]:
            item['image'] = win2linux(item['image'])
            item['label'] = win2linux(item['label'])

with open('/mnt/e/claude/nvidia-medical-stack/data/splits/fl_splits_linux.json', 'w') as f:
    json.dump(data, f, indent=2)

print('Done: fl_splits_linux.json written')
print('site-1 train[0]:', data['site-1']['train'][0]['image'])
print('site-1 val[0]:  ', data['site-1']['val'][0]['image'])

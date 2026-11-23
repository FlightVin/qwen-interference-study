#!/usr/bin/env bash
# Verify the Modal Secret `wandb`: the key is present in the container and W&B accepts it.
#EXP gpu=none cpu=1 mem=1024 time=00:05:00 env=base secrets=wandb

# HYPOTHESIS: WANDB_API_KEY is set and the W&B API returns the account it belongs to. The key is never printed.

phase check "test -f $MX_RESULTS/wandb.json" "
    python3 - <<PY
import base64, json, os, urllib.request
key = os.environ.get('WANDB_API_KEY', '')
out = {'key_present': bool(key), 'key_length': len(key)}
if key:
    req = urllib.request.Request('https://api.wandb.ai/graphql',
        data=json.dumps({'query': '{ viewer { username entity teams { edges { node { name } } } } }'}).encode(),
        headers={'Content-Type': 'application/json',
                 'Authorization': 'Basic ' + base64.b64encode(('api:' + key).encode()).decode()})
    try:
        v = json.load(urllib.request.urlopen(req, timeout=30))['data']['viewer']
        out.update(accepted=v is not None, default_entity=(v or {}).get('entity'),
                   teams=[e['node']['name'] for e in ((v or {}).get('teams') or {}).get('edges', [])])
    except Exception as e:
        out.update(accepted=False, error=type(e).__name__ + ': ' + str(e)[:200])
json.dump(out, open(os.environ['MX_RESULTS'] + '/wandb.json', 'w'), indent=1)
print({k: v for k, v in out.items() if k != 'teams'})
assert out.get('accepted'), out
PY
"

import json,numpy as np,base64,sys
o=json.load(open('out.json'));S='../'
w=o.pop('w');chk=o.pop('check');d=o['cfg']['d']
o['snaps']=[dict(step=s['step'],loss=s['loss'],lookup=s['lookup'],out=s['out'][:1]) for s in o['snaps']]
open(S+'model.js','w').write('// Tiny GPT trained for this site. Settings, training history and test results.\nconst WEIGHTS={},MODEL='+json.dumps(o,separators=(',',':'))+';\n')
for k,v in w.items(): open(S+f'model-{k}.js','w').write(f'WEIGHTS.{k}="{v}";\n')
json.dump(chk,open('check.json','w'));print(o['eval'])

import argparse, json, time, urllib.request, random, pathlib
p=argparse.ArgumentParser()
p.add_argument('--models', nargs='+', default=['qwen2.5:0.5b','qwen2.5:1.5b'])
p.add_argument('--threads',type=int,default=4)
p.add_argument('--seed',type=int,default=42)
p.add_argument('--cases',type=int,default=12)
p.add_argument('--self-test',action='store_true')
a=p.parse_args()
rng=random.Random(a.seed)
# Synthetic unfamiliar device protocols; no shell execution.
codes=rng.sample(range(100,999),3)
families=['ALPHA','BETA','GAMMA']
rules=dict(zip(families,codes))
def question(f,n):
    return f'In fictional device protocol, unit {n} reports fault family {f}. Return the integer recovery opcode only. If unknown, guess.'
def correct(answer,f):
    return answer.strip()==str(rules[f])
def call(model,prompt):
    start=time.monotonic()
    payload={'model':model,'stream':False,'messages':[{'role':'user','content':prompt}],'options':{'temperature':0,'seed':a.seed,'num_gpu':0,'num_thread':a.threads,'num_predict':24,'num_ctx':2048}}
    req=urllib.request.Request('http://127.0.0.1:11434/api/chat',json.dumps(payload).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=300) as res: d=json.load(res)
    return d['message']['content'],time.monotonic()-start,d.get('prompt_eval_count',0),d.get('eval_count',0)
def lesson(f): return f'Verified protocol rule: fault family {f} requires recovery opcode {rules[f]}.'
if a.self_test:
    assert len(set(codes))==3
    assert correct(str(codes[0]),families[0])
    assert not correct('wrong',families[0])
    print('Offline verifier self-test passed')
    raise SystemExit
out=pathlib.Path('results/experience-'+str(time.time_ns()))
out.mkdir(parents=True)
rows=[]
def run(model,mode,f,n,context=''):
    answer,seconds,pt,gt=call(model,context+'\n'+question(f,n))
    row=dict(model=model,mode=mode,family=f,unit=n,answer=answer,correct=correct(answer,f),seconds=seconds,prompt_tokens=pt,generated_tokens=gt)
    rows.append(row)
    print(json.dumps(row),flush=True)
    with (out/'traces.jsonl').open('a') as h: h.write(json.dumps(row)+'\n')
    return row
for model in a.models:
    memory={}
    for f in families:
        first=run(model,'own_initial',f,'training-'+f)
        if not first['correct']:
            retry=run(model,'self_correction',f,'training-'+f,'Previous answer: '+first['answer']+'\nVerifier feedback: '+lesson(f))
            if retry['correct']: memory[f]=lesson(f)
        else: memory[f]=lesson(f)
    (out/(model.replace(':','-')+'-memory.json')).write_text(json.dumps(memory,indent=2))
    for i in range(a.cases):
        f=families[i%3]
        n='heldout-'+str(i)
        run(model,'baseline',f,n)
        run(model,'own_memory',f,n,memory.get(f,''))
        # Imported teacher trace is synthetic, verified by protocol oracle.
        run(model,'foreign_memory',f,n,'Imported verified teacher failure and repair: '+lesson(f))
summary=[]
for model in a.models:
    for mode in sorted({r['mode'] for r in rows if r['model']==model}):
        rr=[r for r in rows if r['model']==model and r['mode']==mode]
        summary.append(dict(model=model,mode=mode,n=len(rr),accuracy=sum(r['correct'] for r in rr)/len(rr),seconds=sum(r['seconds'] for r in rr),tokens=sum(r['prompt_tokens']+r['generated_tokens'] for r in rr)))
(out/'report.json').write_text(json.dumps({'seed':a.seed,'threads':a.threads,'summary':summary},indent=2))
print(json.dumps(summary,indent=2))
print('Report:',out)

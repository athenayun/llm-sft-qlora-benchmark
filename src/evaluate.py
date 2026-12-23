import statistics
from contextlib import nullcontext
from .common import config,save
from .data import get_split
from .model import load_model
from .inference import predict

def main():
    c=config(); ds=get_split(c,'test')
    model,tok,_=load_model(c,adapter=c['output']+'/adapter')
    results={}
    for name in ['baseline','fine_tuned']:
        with model.disable_adapter() if name=='baseline' else nullcontext():
            predict(model,tok,ds[0]['prompt']) # warmup excluded
            rows=[]
            for i,r in enumerate(ds):
                p=predict(model,tok,r['prompt']); rows.append(dict(p,index=i,expected=r['answer'],correct=p['answer']==r['answer']))
            results[name]={'n':len(rows),'accuracy':sum(r['correct'] for r in rows)/len(rows),'invalid_rate':sum(r['answer'] is None for r in rows)/len(rows),'median_latency_seconds':statistics.median(r['seconds'] for r in rows),'generation_tokens_per_second':sum(r['generated_tokens'] for r in rows)/sum(r['seconds'] for r in rows)}
            save(c,name+'_predictions.json',rows)
    save(c,'evaluation.json',results); print(results)
if __name__=='__main__': main()

import re
import time
import torch

def parse_answer(text):
    m=re.fullmatch(r'\s*([A-D])\s*[.)]?\s*',text, re.I)
    return m.group(1).upper() if m else None

@torch.inference_mode()
def predict(model,tok,prompt):
    model.eval()
    text=tok.apply_chat_template(prompt,tokenize=False,add_generation_prompt=True)
    inputs=tok(text,return_tensors='pt',add_special_tokens=False).to(model.device)
    gpu=model.device.type=='cuda'
    if gpu: torch.cuda.synchronize()
    start=time.perf_counter()
    out=model.generate(**inputs,max_new_tokens=8,do_sample=False,pad_token_id=tok.pad_token_id,use_cache=True)
    if gpu: torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    new=out[0,inputs['input_ids'].shape[1]:]
    raw=tok.decode(new,skip_special_tokens=True).strip()
    return {'raw':raw,'answer':parse_answer(raw),'seconds':elapsed,'generated_tokens':len(new)}

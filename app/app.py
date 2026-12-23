import os
from contextlib import nullcontext
import gradio as gr
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import PeftModel
from inference import predict

BASE=os.getenv('BASE_MODEL','Qwen/Qwen2.5-1.5B-Instruct')
ADAPTER=os.getenv('ADAPTER_ID')
if not ADAPTER: raise RuntimeError('Set ADAPTER_ID in Space variables')
device='cuda' if torch.cuda.is_available() else 'cpu'
tok=AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None: tok.pad_token=tok.eos_token
model=PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(BASE,torch_dtype=torch.float16 if device=='cuda' else torch.float32).to(device),ADAPTER)
model.eval()
def compare(question,a,b,c,d):
    if not all(x.strip() for x in (question,a,b,c,d)): raise gr.Error('Enter a question and all four options.')
    prompt=[{'role':'system','content':'Answer the medical examination question with only the letter of the correct option. This is an educational task.'},{'role':'user','content':question+'\n'+'\n'.join(f'{k}. {v}' for k,v in zip('ABCD',(a,b,c,d)))}]
    if len(tok.apply_chat_template(prompt,tokenize=True))>1024: raise gr.Error('Question is too long.')
    with model.disable_adapter(): baseline=predict(model,tok,prompt)
    tuned=predict(model,tok,prompt)
    return baseline,tuned
with gr.Blocks() as demo:
    gr.Markdown('# Medical QA fine-tuning comparison\nEducational exam questions only. Not medical advice or clinical decision support. CPU demo uses unquantized weights; latency is not comparable to CUDA benchmark.')
    q=gr.Textbox(label='Question',value='Which hormone primarily lowers blood glucose?')
    with gr.Row():
        a=gr.Textbox(label='A',value='Glucagon'); b=gr.Textbox(label='B',value='Insulin')
        c=gr.Textbox(label='C',value='Cortisol'); d=gr.Textbox(label='D',value='Adrenaline')
    run=gr.Button('Compare')
    with gr.Row():
        x=gr.JSON(label='Pretrained'); y=gr.JSON(label='Fine-tuned')
    run.click(compare,[q,a,b,c,d],[x,y],concurrency_limit=1)
if __name__=='__main__': demo.queue(default_concurrency_limit=1).launch()

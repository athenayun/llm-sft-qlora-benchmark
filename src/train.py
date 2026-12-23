import time
import torch
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer
from transformers import set_seed
from .common import config, save
from .data import training_split
from .model import load_model

def main():
    c=config(); set_seed(c['seed'])
    model,tok,bf16=load_model(c,training=True)
    train=training_split(c,tok,'train'); val=training_split(c,tok,'validation')
    model.config.use_cache=False
    args=SFTConfig(output_dir=c['output'], max_length=c['max_length'], completion_only_loss=True, num_train_epochs=c['epochs'], per_device_train_batch_size=c['batch_size'], per_device_eval_batch_size=1, gradient_accumulation_steps=c['gradient_accumulation'], learning_rate=c['learning_rate'], warmup_steps=0, fp16=not bf16,bf16=bf16,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False}, optim='adamw_torch', logging_steps=5,eval_strategy='epoch',save_strategy='no',report_to='none',seed=c['seed'])
    peft=LoraConfig(r=c['rank'],lora_alpha=2*c['rank'],lora_dropout=.05,target_modules=['q_proj','k_proj','v_proj','o_proj'],task_type='CAUSAL_LM')
    trainer=SFTTrainer(model=model,args=args,train_dataset=train,eval_dataset=val,processing_class=tok,peft_config=peft)
    trainer.model.print_trainable_parameters()
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); start=time.perf_counter()
    result=trainer.train(); torch.cuda.synchronize()
    metrics={**result.metrics,'wall_seconds':time.perf_counter()-start,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'gpu':torch.cuda.get_device_name(),'train_samples':len(train),'validation_samples':len(val),'precision':'bf16' if bf16 else 'fp16'}
    trainer.save_model(c['output']+'/adapter'); tok.save_pretrained(c['output']+'/adapter')
    save(c,'training.json',metrics); save(c,'config.json',c)
if __name__=='__main__': main()

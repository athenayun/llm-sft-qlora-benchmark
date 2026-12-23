import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

def load_model(c, adapter=None, training=False):
    gpu = torch.cuda.is_available()
    if training and not gpu:
        raise RuntimeError('Training requires a CUDA GPU')
    bf16 = gpu and torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16 if gpu else torch.float32
    kwargs = {'torch_dtype':dtype, 'device_map':{'':0} if gpu else {'':'cpu'}}
    if gpu and c['method']=='qlora':
        kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(c['model'], **kwargs)
    tok = AutoTokenizer.from_pretrained(c['model'])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    return model,tok,bf16

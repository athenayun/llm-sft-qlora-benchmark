from datasets import load_dataset

SYSTEM = 'Answer the medical examination question with only the letter of the correct option. This is an educational task.'

def format_row(row):
    options = row['options']
    if not isinstance(options, dict) or not options:
        raise ValueError('Unexpected MedQA options schema')
    answer = str(row['answer_idx']).strip().upper()
    if answer not in options:
        raise ValueError(f'Invalid answer key: {answer}')
    question = row['question'].strip() + '\n' + '\n'.join(f'{k}. {v}' for k,v in sorted(options.items()))
    return {'prompt': [{'role':'system','content':SYSTEM}, {'role':'user','content':question}], 'completion':[{'role':'assistant','content':answer}], 'answer':answer, 'question':question}

def get_split(c, split):
    # Four-option English MedQA mirror; original predefined splits.
    ds = load_dataset('GBaker/MedQA-USMLE-4-options', split=split)
    n = c.get(f'{split}_samples')
    if n is not None:
        ds = ds.shuffle(seed=c['seed']).select(range(min(n,len(ds))))
    return ds.map(format_row, remove_columns=ds.column_names)

def training_split(c, tokenizer, split):
    ds = get_split(c, split)
    def fits(r):
        return len(tokenizer.apply_chat_template(r['prompt']+r['completion'], tokenize=True)) <= c['max_length']
    filtered = ds.filter(fits)
    print(f'{split}: {len(filtered)}/{len(ds)} examples fit context')
    if not len(filtered):
        raise ValueError('No examples fit max_length')
    return filtered.remove_columns(['answer','question'])

from pathlib import Path
from huggingface_hub import HfApi
from src.common import config

def main():
    c=config(); repo=c['hub_id']; p=Path(c['output'])
    if not repo: raise SystemExit('Specify --hub-id USER/MODEL')
    if not (p/'evaluation.json').exists(): raise SystemExit('Evaluate before publishing')
    adapter=p/'adapter'
    (adapter/'README.md').write_text(f'---\nbase_model: {c["model"]}\nlibrary_name: peft\n---\n# Medical QA adapter\nEducational multiple-choice benchmark only; not for clinical use.\nTraining method: {c["method"]}. Dataset: GBaker/MedQA-USMLE-4-options.\nSee evaluation.json for held-out subset metrics.\n')
    api=HfApi(); api.create_repo(repo,repo_type='model',exist_ok=True,private=True)
    api.upload_folder(repo_id=repo,folder_path=str(adapter))
    api.upload_file(repo_id=repo,path_or_fileobj=str(p/'evaluation.json'),path_in_repo='evaluation.json')
    print('Uploaded. Review licensing and model card before making public.')
if __name__=='__main__': main()

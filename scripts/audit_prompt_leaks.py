"""Find LoCoMo QA gold answers embedded in live (non-docstring) string literals of a staged repo."""
import json,re,ast,glob,sys
repo=sys.argv[1]
d=json.load(open('memory-self-play/data/raw/locomo10.json'))
norm=lambda s:' '.join(re.sub(r'[^a-z0-9 ]',' ',str(s).lower()).split())
GENERIC={'last week','last year','last month','yes','no','once','twice'}
golds=set()
for c in d:
    for q in c['qa']:
        a=q.get('answer')
        if a is None: continue
        n=norm(a)
        if n in GENERIC: continue
        if len(n.split())>=2 or re.search(r'\d',n): golds.add((c['sample_id'],n))
skip_files=('memsp/locomo.py',)
hits=set()
for f in glob.glob(f'{repo}/quarl/**/*.py',recursive=True):
    rel=f.split('quarl/',1)[1]
    if rel in skip_files: continue
    src=open(f).read(); t=ast.parse(src)
    docs={id(n.body[0].value) for n in ast.walk(t) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,ast.Module)) and n.body and isinstance(n.body[0],ast.Expr) and isinstance(n.body[0].value,ast.Constant)}
    for n in ast.walk(t):
        if isinstance(n,ast.Constant) and isinstance(n.value,str) and id(n) not in docs and len(n.value)>20:
            s=' '+norm(n.value)+' '
            for sid,a in golds:
                if ' '+a+' ' in s: hits.add((rel,n.lineno,sid,a))
for h in sorted(hits): print(h)
print(len(hits),'hits')

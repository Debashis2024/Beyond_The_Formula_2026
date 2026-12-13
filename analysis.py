"""Beyond the Formula: reproducible corpus, simulation and reviewed analysis."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import re, json, hashlib, unicodedata, itertools, math, platform, warnings, sys, argparse, shutil
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import scipy
from scipy.special import expit, xlogy
from scipy.sparse import hstack, csr_matrix
from numpy.polynomial.hermite import hermgauss
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

SEED=20261213
SPLIT_SEEDS=[SEED+i*101 for i in range(5)]
LAM=np.array([.0001,.001,.01,.1,1.])
LABELS=['attribution','instruction','question_condition','other']
NAMES=['appropriation','identification','self_ascription']
REPO='linhgiang/early-buddhist-texts'
FILE='early_buddhist_texts.parquet'
PAL=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.dpi':130,'savefig.dpi':320,'axes.prop_cycle':plt.cycler(color=PAL)})
ROOT=Path('beyond_formula_run')

def setup(root):
    global ROOT
    ROOT=Path(root)
    for p in ['data','review','tables','figures','diagnostics','simulation','empirical']:(ROOT/p).mkdir(parents=True,exist_ok=True)

def dump(obj,path):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str)); tmp.replace(path)

def table(df,name,folder='tables'):
    p=ROOT/folder/name; df.to_csv(p.with_suffix('.csv'),index=False)
    if folder=='tables':
        p.with_suffix('.tex').write_text(df.to_latex(index=False,escape=True,float_format=lambda x:f'{x:.4f}'),encoding='utf8')

def fig(f,name):
    f.tight_layout(); f.savefig(ROOT/'figures'/f'{name}.png',bbox_inches='tight'); f.savefig(ROOT/'figures'/f'{name}.pdf',bbox_inches='tight'); plt.close(f)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def norm(s):return unicodedata.normalize('NFC',str(s)).replace('’',"'").replace('‘',"'").replace('ṁ','ṃ')
def toks(s):return re.findall(r'[^\W\d_]+',norm(s).lower(),re.UNICODE)
def natural(s):return tuple((0,int(x)) if x.isdigit() else (1,x) for x in re.split(r'(\d+)',str(s)))
# Negative alternatives precede positives; quotation and whitespace variants are allowed.
PATTERNS=[('appropriation','negative',r'n[\s\']*eta[ṃṁ]\s+mama'),('appropriation','positive',r'eta[ṃṁ]\s+mama'),('identification','negative',r'n\s*eso\s*(?:ha[mṃ]\s*asmi|ha?masmi|\s*aha[mṃ]\s+asmi)'),('identification','positive',r'eso\s*(?:ha[mṃ]\s*asmi|ha?masmi|\s*aha[mṃ]\s+asmi)'),('self_ascription','negative',r'na\s+m(?:e\s*so|eso)\s+attā|na\s+eso\s+me\s+attā'),('self_ascription','positive',r'eso\s+me\s+attā')]
# Extra explicit variants including eso ham asmi / eso 'ham asmi.
PATTERNS[2]=('identification','negative',r'(?:n\s*eso|na\s+eso)[\s\']*(?:ha[mṃ]\s*asmi|hamasmi|aha[mṃ]\s*asmi)')
PATTERNS[3]=('identification','positive',r'eso[\s\']*(?:ha[mṃ]\s*asmi|hamasmi|aha[mṃ]\s*asmi)')
RX=re.compile('|'.join(f'(?P<p{i}>(?<!\\w)(?:{p})(?!\\w))' for i,(_,_,p) in enumerate(PATTERNS)),re.I)
EN=re.compile(r'\b(?:not mine|this is mine|that is mine|i am (?:not )?this|this is (?:not )?my self|this is (?:not )?myself|not my self|not myself)\b',re.I)
AGG={'form':r'\brūp\w*','feeling':r'\bvedan\w*','perception':r'\bsaññ\w*','formations':r'\bsaṅkhār\w*','consciousness':r'\bviññāṇ\w*','collective':r'\bkhandh\w*'}
ABBR=re.compile(r'…|\.\.\.|\bpeyyāla\w*|\bpe\b',re.I)
CUES={'pali':r'\b(?:samanupass\w*|pass\w*|daṭṭhabb\w*|maññ\w*|hoti|hotī|kacci|kiṃ|kathaṃ|iti|evaṃ|yathā|netaṃ|neso)\b','english':r'\b(?:regard\w*|consider\w*|see\w*|should|must|appropriate|think\w*|suppose|if|whether|ask\w*|said|say\w*|question\w*)\b'}

def mask(s):return re.sub(r'(?:\bFOCALMASK\b\W*)+',' FOCALMASK ',RX.sub(' FOCALMASK ',s),flags=re.I)

def download(revision=None,local=None):
    p=ROOT/'data'/FILE; meta=ROOT/'data'/'provenance.json'
    if local:
        if Path(local).resolve()!=p.resolve():shutil.copy2(local,p)
        rev='local_file'; url=str(local)
    elif p.exists() and meta.exists():
        old=json.loads(meta.read_text()); assert sha(p)==old['sha256'],'Cached parquet changed'; assert revision is None or old['revision']==revision,'Requested revision differs from cached source'; return pd.read_parquet(p)
    else:
        from huggingface_hub import HfApi,hf_hub_download
        rev=HfApi().dataset_info(REPO,revision=revision or 'main').sha
        q=hf_hub_download(REPO,FILE,repo_type='dataset',revision=rev); shutil.copy2(q,p)
        url=f'https://huggingface.co/datasets/{REPO}/resolve/{rev}/{FILE}'
    d=pd.read_parquet(p); dump({'url':url,'revision':rev,'sha256':sha(p),'retrieved_utc':datetime.now(timezone.utc).isoformat(),'rows':len(d),'schema':{k:str(v) for k,v in d.dtypes.items()}},meta);return d

def audit(d):
    required=['segment_id','sutta_id','nikaya_code','text_pali','text_english']; missing=set(required)-set(d); assert not missing,f'Missing fields {missing}'
    table(pd.DataFrame({'field':d.columns,'missing':d.isna().sum().values,'dtype':d.dtypes.astype(str).values}),'T1_schema')
    d=d.copy().fillna(''); d['nikaya_code']=d.nikaya_code.astype(str).str.lower();
    table(d.groupby('nikaya_code').agg(rows=('segment_id','size'),discourses=('sutta_id','nunique')).reset_index(),'T1_collections')
    valid=d.segment_id.ne('')&d.sutta_id.ne(''); key=['sutta_id','segment_id']; unique=d.drop_duplicates(subset=key+['text_pali','text_english']); conflict=unique.duplicated(key,keep=False)
    table(unique[conflict],'conflicting_ids','diagnostics'); bad=set(map(tuple,unique.loc[conflict,key].values)); d=d[valid].drop_duplicates(key+['text_pali','text_english']); d=d[~pd.MultiIndex.from_frame(d[key]).isin(bad)]
    # Numeric segment suffixes only for primary analyses; record ambiguous IDs.
    valid_order=d.segment_id.astype(str).str.match(r'^.+:\d+(?:\.\d+)*$'); table(d[~valid_order],'ambiguous_segment_ids','diagnostics');
    flow={'raw_rows':len(unique)+0,'deduplicated_nonconflicting':len(d),'ambiguous_order':int((~valid_order).sum()),'empty_pali':int(d.text_pali.eq('').sum()),'abbreviated_segments':int(d.text_pali.str.contains(ABBR).sum())}
    # Do not join over ambiguous IDs; conservatively exclude affected discourses from primary retrieval.
    # Header IDs :0.x are retained for order but excluded from event matching if they contain no formula.
    bad_d=set(d.loc[~valid_order,'sutta_id']); d=d[~d.sutta_id.isin(bad_d)]; flow['discourses_excluded_for_order']=len(bad_d)
    table(d[d.sutta_id.isin(['sn22.45','sn22.59'])].sort_values('segment_id',key=lambda s:s.map(natural)),'ordering_anchor_passages','diagnostics')
    return d,flow

def extract(d):
    events=[]; clauses=[]; english_only=[]; negatives=[]
    for sid,g in tqdm(d.groupby('sutta_id',sort=True),desc='Retrieve formula events',unit='discourse'):
        g=g.iloc[sorted(range(len(g)),key=lambda j:natural(g.iloc[j].segment_id))]; rows=g.to_dict('records'); p=[norm(r['text_pali']) for r in rows]; en=[norm(r['text_english']) for r in rows]; starts=np.cumsum([0]+[len(s)+1 for s in p[:-1]]); ends=starts+np.array(list(map(len,p))); text=' '.join(p); hits=list(RX.finditer(text)); groups=[]
        # Join adjacent clauses only if intervening material is punctuation/quotation; reviewers verify boundaries.
        for m in hits:
            if groups and not re.search(r'\w',text[groups[-1][-1].end():m.start()]) and len({PATTERNS[int(x.lastgroup[1:])][0] for x in groups[-1]}|{PATTERNS[int(m.lastgroup[1:])][0]})>len({PATTERNS[int(x.lastgroup[1:])][0] for x in groups[-1]}):groups[-1].append(m)
            else:groups.append([m])
        hitseg=set()
        for ms in groups:
            a,b=ms[0].start(),ms[-1].end(); ids=np.flatnonzero((starts<b)&(ends>a));
            if not len(ids):continue
            hitseg.update(ids.tolist()); lo,hi=int(ids[0]),int(ids[-1]); source=[rows[j]['segment_id'] for j in ids]; offsets=[[rows[j]['segment_id'],int(max(a-starts[j],0)),int(min(b-starts[j],len(p[j])))] for j in ids]; span=text[a:b]; eid=hashlib.sha256(f'{sid}|{offsets}|{span}'.encode()).hexdigest()[:20]
            att=defaultdict(set)
            for m in ms:
                name,pol,_=PATTERNS[int(m.lastgroup[1:])]; att[name].add(pol); clauses.append({'event_id':eid,'attitude':name,'polarity':pol,'span':m.group(),'offset_discourse':m.start()})
            pols=[('mixed' if len(att[x])==2 else next(iter(att[x])) if att[x] else 'absent') for x in NAMES]; desc='|'.join(pols); present=[x for x in pols if x!='absent']; pol=present[0] if len(set(present))==1 else 'mixed'; l=toks(text[:a])[-160:]; r=toks(text[b:])[:160]; el=toks(' '.join(en[:lo]))[-160:]; er=toks(' '.join(en[hi+1:]))[:160]; context=' '.join(l[-25:]+r[:25]); refs=[k for k,v in AGG.items() if re.search(v,context)]; ref=refs[0] if len(refs)==1 else 'unknown';
            events.append(dict(event_id=eid,sutta_id=sid,nikaya=rows[lo]['nikaya_code'],segment_ids=json.dumps(source,ensure_ascii=False),offsets_nfc=json.dumps(offsets,ensure_ascii=False),start_offset=a,end_offset=b,pali_span=span,english_span=' '.join(en[lo:hi+1]),raw_source_pali=json.dumps([rows[j]['text_pali'] for j in ids],ensure_ascii=False),normalized_source_pali=json.dumps([p[j] for j in ids],ensure_ascii=False),attitude_set='|'.join(x for x in NAMES if att[x]),polarity_1=pols[0],polarity_2=pols[1],polarity_3=pols[2],descriptor=desc,polarity=pol,bundle=int(len(present)==3),referent_suggestion=ref,abbreviation_flag=bool(ABBR.search(' '.join(p[max(0,lo-1):hi+2]))),left_pali_160=' '.join(l),right_pali_160=' '.join(r),left_english_160=' '.join(el),right_english_160=' '.join(er),source_url='https://suttacentral.net/'+str(sid),window=' '.join(l[-80:]+toks(span)+r[:80]),source_title=rows[lo].get('sutta_title_en',''),left_boundary=int(len(l)<80),right_boundary=int(len(r)<80),left_context_tokens=len(l),right_context_tokens=len(r)))
        for j,row in enumerate(rows):
            if j not in hitseg and EN.search(en[j]):english_only.append({**row,'review_reason':'English cue without Pali hit','source_url':'https://suttacentral.net/'+str(sid)})
            elif j not in hitseg and p[j] and not EN.search(en[j]):negatives.append({k:row.get(k,'') for k in ['sutta_id','segment_id','nikaya_code','text_pali','text_english']})
    e=pd.DataFrame(events); assert len(e),'No Pali candidates found; inspect source and patterns.'; table(pd.DataFrame(clauses),'candidate_clauses','data'); table(pd.DataFrame(english_only),'english_only_review','review'); neg=pd.DataFrame(negatives); table(neg.sample(min(200,len(neg)),random_state=SEED),'candidate_negative_audit','review');return e

class UF:
    def __init__(self,keys):self.p={x:x for x in keys}
    def find(self,x):
        while self.p[x]!=x:self.p[x]=self.p[self.p[x]];x=self.p[x]
        return x
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b:self.p[max(a,b)]=min(a,b)

def grouping(e):
    # Exact inverted-index enumeration with size bound, using unique windows for scalability.
    ufs={t:UF(sorted(e.sutta_id.unique())) for t in ['exact','075','085','095']}; by=defaultdict(set)
    for s,w in zip(e.sutta_id,e.window):by[w].add(s)
    entries=[]
    for w,ds in sorted(by.items()):
        ts=w.split(); ss=sorted(ds)
        if len(ts)>=12:
            for other in ss[1:]:
                for uf in ufs.values():uf.union(ss[0],other)
            shingles=set(zip(*(ts[j:] for j in range(5))))
            if shingles:entries.append((ss[0],shingles))
    # smallest threshold .75; exact overlap counts for all candidates sharing a shingle.
    inv=defaultdict(list); edges=Counter()
    for i,(d,a) in enumerate(tqdm(entries,desc='Exact duplicate-graph search',unit='window')):
        cnt=Counter(j for sh in a for j in inv[sh] if .75*len(a)<=len(entries[j][1])<=len(a)/.75)
        for j,c in cnt.items():
            b=entries[j][1]; score=c/(len(a)+len(b)-c)
            for t,thr in [('075',.75),('085',.85),('095',.95)]:
                if score>=thr:ufs[t].union(d,entries[j][0]);edges[t]+=1
        for sh in a:inv[sh].append(i)
    for t,uf in ufs.items():e['group_'+t]=e.sutta_id.map(uf.find)
    e['component_id']=e.group_085; e['exact_window_id']=e.window.map(lambda s:hashlib.sha256(s.encode()).hexdigest()[:20]); dump(dict(edges),ROOT/'diagnostics'/'duplicate_edges.json');return e

def prepare(revision=None,local=None):
    d=download(revision,local); raw_n=len(d); d,flow=audit(d); flow['raw_rows']=raw_n; e=grouping(extract(d)); e['primary_collection']=e.nikaya.isin(['dn','mn','sn','an']); e['phase']='not_sampled';e['inclusion_probability']=0.;rng=np.random.default_rng(SEED)
    core=e[e.primary_collection]; groups=core.groupby('component_id').agg(n=('event_id','size'),nd=('sutta_id','nunique'),stratum=('nikaya',lambda x:sorted(set(x))[0] if x.nunique()==1 else 'mixed'));dev=[]; n=nd=0
    for g in rng.permutation(groups.index):
        if n>=60 and nd>=15:break
        # Preserve a substantial confirmatory pool when possible.
        if len(dev)>=max(1,len(groups)//4):break
        dev.append(g);n+=groups.loc[g,'n'];nd+=groups.loc[g,'nd']
    e.loc[e.component_id.isin(dev),'phase']='development'; rem=groups.drop(dev); chosen=[]
    if rem.n.sum()<=600:
        chosen=list(rem.index); probs={g:1. for g in chosen}
    else:
        # Fixed-size SRS of components within strata; probabilities k/N are known.
        probs={}; frac=min(1,500/rem.n.sum())
        for s,b in rem.groupby('stratum'):
            k=min(len(b),max(1,round(frac*len(b)))); draw=rng.choice(b.index,k,replace=False);chosen.extend(draw);probs.update({g:k/len(b) for g in draw})
    ix=e.component_id.isin(chosen)&e.primary_collection;e.loc[ix,'phase']='confirmatory';e.loc[ix,'inclusion_probability']=e.loc[ix,'component_id'].map(probs);e['stratum']=e.component_id.map(groups.stratum).fillna('exploratory');
    table(e,'candidate_events','data'); review=e[e.phase.isin(['development','confirmatory'])].copy();
    for c in ['eligible','label_reader1','label_reader2','label_final','referent','evaluation','reason','reader1_id','reader2_id','boundary_verified','attitudes_verified']:review[c]=''
    review['codebook_version']='1.0'; table(review,'review_template','review');
    # Independent audit draw from candidate pool; review separately before assessing precision.
    audit_sample=e.sample(min(100,len(e)),random_state=SEED+7).copy();audit_sample['retrieval_confirmed']='';table(audit_sample,'candidate_precision_audit','review');
    flow.update({'candidate_events':len(e),'candidate_discourses':e.sutta_id.nunique(),'primary_candidates':len(core),'components':core.component_id.nunique(),'development_events':int(e.phase.eq('development').sum()),'review_events':int(e.phase.eq('confirmatory').sum())}); dump(flow,ROOT/'diagnostics'/'flow.json');table(pd.DataFrame(list(flow.items()),columns=['stage','count']),'T1_flow');
    f,ax=plt.subplots(figsize=(9,5)); keys=['candidate_events','primary_candidates','development_events','review_events']; ax.barh(keys,[flow[k] for k in keys],color=PAL[:4]);ax.invert_yaxis();ax.set_xlabel('Candidate events');ax.set_title('Corpus retrieval and annotation allocation');fig(f,'F1a_flow');
    f,ax=plt.subplots(figsize=(7,4)); sizes=core.groupby('component_id').size();ax.hist(sizes,bins=min(30,max(1,sizes.nunique())),color=PAL[0],edgecolor='white');ax.set(xlabel='Events per duplicate component',ylabel='Components',title='Dependence structure of candidate corpus');fig(f,'F1b_component_sizes')
    print(f'Review template: {ROOT}/review/review_template.csv ({len(review)} rows). No confirmatory labels have been generated.')
    return e

def weights(d,mode='discourse'):
    w=1/d.inclusion_probability.to_numpy(float)
    if mode=='discourse':w=w/d.groupby('sutta_id').event_id.transform('size').to_numpy()
    return w/w.sum()

def splits(y,g,k,seed,grouped=True):
    y=np.asarray(y);g=np.asarray(g); classes=set(y)
    for n in range(min(k,len(set(g)) if grouped else len(y)),1,-1):
        try:
            obj=StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed) if grouped else StratifiedKFold(n_splits=n,shuffle=True,random_state=seed)
            ss=list(obj.split(np.zeros(len(y)),y,g if grouped else None))
            if all(set(y[a])==classes and len(b)>0 for a,b in ss):return ss
        except ValueError:pass
    raise ValueError('No valid folds with all classes in training')

def clip(p,eps=1e-6):
    p=np.maximum(p,eps);return p/p.sum(axis=1,keepdims=True)

def fit_lr(X,y,w,lam):
    # sklearn lbfgs minimizes weighted mean log loss + 1/(2*C*sum(w))*||beta||².
    w=np.asarray(w);w=w/w.sum();m=LogisticRegression(C=1/lam,solver='lbfgs',max_iter=500,tol=1e-7);m.fit(X,y,sample_weight=w);return m

def loss(p,y):return -np.log2(clip(p)[np.arange(len(y)),y])
def tune_numeric(X,y,g,seed,grouped=True):
    ss=splits(y,g,3,seed,grouped); scores=[]
    for lam in LAM:
        acc=0.;n=0
        for a,b in ss:
            m=fit_lr(X[a],y[a],np.ones(len(a)),lam);acc+=loss(m.predict_proba(X[b]),y[b]).sum();n+=len(b)
        scores.append(acc/n)
    return LAM[np.argmin(scores)]

def oracle(beta,sigma,flip=0):
    x,w=hermgauss(48); p=np.array([[np.dot(w,expit(.7*(2*f-1)+beta*(2*c-1)+np.sqrt(2)*sigma*x))/np.sqrt(np.pi) for c in [0,1]] for f in [0,1]]); p=flip+(1-2*flip)*p
    H=lambda z:-(xlogy(z,z)+xlogy(1-z,1-z))/np.log(2)
    return float(H(p.mean(axis=1)).mean()-H(p).mean())

def boot_gain(D,w,g,n=2000,seed=SEED,strata=None):
    f=pd.DataFrame({'d':D*w,'w':w,'g':g,'s':np.asarray(strata) if strata is not None else 'all'}); a=f.groupby(['s','g'],sort=True)[['d','w']].sum().reset_index();rng=np.random.default_rng(seed); num=np.zeros(n);den=np.zeros(n)
    for _,b in a.groupby('s'):
        v=b[['d','w']].to_numpy(); ix=rng.integers(0,len(v),size=(n,len(v))); z=v[ix].sum(axis=1);num+=z[:,0];den+=z[:,1]
    return np.quantile(num/den,[.025,.975])

def sim_rep(beta,sigma,G,rep,flip=0,leak=False):
    seed=int(np.random.SeedSequence([SEED,int(beta*100),int(sigma*100),G,rep,int(flip*100),int(leak)]).generate_state(1)[0]);rng=np.random.default_rng(seed);f=rng.integers(0,2,G);c=rng.integers(0,2,G);u=rng.normal(0,sigma,G);g=np.repeat(np.arange(G),5);F=f[g];C=c[g];y=rng.binomial(1,expit(.7*(2*F-1)+beta*(2*C-1)+u[g]));y=np.where(rng.random(len(y))<flip,1-y,y); X0=(2*F-1)[:,None];X1=np.column_stack((X0,2*C-1));truth=oracle(beta,sigma,flip)
    out={'beta_C':beta,'sigma':sigma,'groups':G,'rep':rep,'flip':flip,'experiment':'leakage' if leak else 'primary' if flip==0 else 'label_error','oracle':truth,'seed':seed}
    if len(set(y))<2:return {**out,'status':'one_class'}
    if leak:X1=np.column_stack([X1,np.eye(G)[g]])
    for grouped in ([True,False] if leak else [True]):
        p0=np.zeros((len(y),2));p1=p0.copy()
        for j,(a,b) in enumerate(splits(y,g,5,seed,grouped)):
            for X,p in [(X0,p0),(X1,p1)]:
                l=tune_numeric(X[a],y[a],g[a],(seed+j+1)%(2**32-1),grouped);p[b]=fit_lr(X[a],y[a],np.ones(len(a)),l).predict_proba(X[b])
        D=loss(p0,y)-loss(p1,y); key='group' if grouped else 'row';out['gain_'+key]=D.mean();out['loss0_'+key]=loss(p0,y).mean();out['loss1_'+key]=loss(p1,y).mean()
        if grouped:
            lo,hi=boot_gain(D,np.ones(len(y))/len(y),g,2000,seed);out.update(lo=lo,hi=hi,oracle_in_interval=lo<=truth<=hi)
    return {**out,'status':'ok'}

def simulate(reps=100,leak_reps=100,noise_reps=0):
    from threadpoolctl import threadpool_limits
    path=ROOT/'simulation'/'replicates.csv'; config={'reps':reps,'leak_reps':leak_reps,'noise_reps':noise_reps,'seed':SEED,'lambda':LAM.tolist(),'bootstrap':2000};dump(config,ROOT/'simulation'/'config.json')
    tasks=[(b,s,g,r,0,False) for b,s,g in itertools.product([0,.5,1.5],[0,1],[40,100]) for r in range(reps)]+[(.5,s,100,r,0,True) for s in [0,1] for r in range(leak_reps)]+[(.5,1,100,r,f,False) for f in [.05,.15] for r in range(noise_reps)]
    old=pd.read_csv(path).to_dict('records') if path.exists() else []; done={(float(r['beta_C']),float(r['sigma']),int(r['groups']),int(r['rep']),float(r['flip']),r['experiment']=='leakage') for r in old}; results=old[:]
    with threadpool_limits(limits=1):
        for task in tqdm(tasks,desc='Monte Carlo experiments',unit='replicate'):
            if task in done:continue
            try:r=sim_rep(*task)
            except ValueError as ex:
                b,s,g,i,f,l=task;r=dict(beta_C=b,sigma=s,groups=g,rep=i,flip=f,experiment='leakage' if l else 'primary' if f==0 else 'label_error',status=str(ex))
            results.append(r)
            if len(results)%10==0:
                tmp=path.with_suffix('.tmp');pd.DataFrame(results).to_csv(tmp,index=False);tmp.replace(path)
    # Only summarize requested settings (a smoke run must not alter the full run).
    pd.DataFrame(results).to_csv(path,index=False); df=pd.DataFrame(results); keys=set(tasks); df=df[[ (float(r.beta_C),float(r.sigma),int(r.groups),int(r.rep),float(r.flip),r.experiment=='leakage') in keys for r in df.itertuples() ]]; table(df,'simulation_all_requested','simulation');
    if not len(df) or 'gain_group' not in df:return
    ok=df[df.status.eq('ok')];rows=[]
    for key,b in ok.groupby(['experiment','beta_C','sigma','groups','flip']):
        v=b.gain_group; truth=b.oracle.iloc[0];rows.append(dict(zip(['experiment','beta_C','sigma','groups','flip'],key))|dict(n=len(b),oracle=truth,mean_gain=v.mean(),bias=v.mean()-truth,MCSE=v.std(ddof=1)/np.sqrt(len(v)),mean_absolute_deviation=np.mean(abs(v-truth)),positive_fraction=np.mean(v>0),oracle_interval_fraction=b.oracle_in_interval.mean(),row_gain=b.gain_row.mean() if 'gain_row' in b else np.nan))
    summary=pd.DataFrame(rows);table(summary,'T_simulation_summary'); primary=summary[summary.experiment.eq('primary')];
    if len(primary):
        f,ax=plt.subplots(figsize=(9,5));
        for i,((s,g),b) in enumerate(primary.groupby(['sigma','groups'])):
            b=b.sort_values('beta_C');ax.errorbar(b.beta_C+i*.018,b.mean_gain,yerr=1.96*b.MCSE.fillna(0),marker='o',capsize=3,label=f'σ={s:g}, G={g}',color=PAL[i]);ax.plot(b.beta_C,b.oracle,ls='--',color=PAL[i],alpha=.65)
        ax.axhline(0,color='gray',lw=.8);ax.set(xlabel='Context coefficient',ylabel='Predictive gain (bits)',title='Monte Carlo gain versus oracle information');ax.legend(frameon=False,ncol=2);fig(f,'F5a_simulation')
    le=summary[summary.experiment.eq('leakage')]
    if len(le):
        f,ax=plt.subplots(figsize=(7,4));x=np.arange(len(le));ax.bar(x-.18,le.mean_gain,.36,label='Group-disjoint',color=PAL[0]);ax.bar(x+.18,le.row_gain,.36,label='Row-wise',color=PAL[1]);ax.set_xticks(x,[f'σ={s:g}' for s in le.sigma]);ax.set(ylabel='Gain (bits)',title='Artificial fingerprint leakage experiment');ax.legend(frameon=False);fig(f,'F5b_leakage')
    print('Simulation complete; checkpoint:',path)

# -------- reviewed empirical analysis --------
def load_review(path):
    original=pd.read_csv(ROOT/'review'/'review_template.csv',keep_default_na=False);r=pd.read_csv(path,keep_default_na=False,dtype=str);assert r.event_id.is_unique,'Duplicate reviewed IDs'; assert set(r.event_id)==set(original.event_id),'Review must retain all frozen template IDs';r=r.set_index('event_id').loc[original.event_id].reset_index();
    editable=['eligible','label_reader1','label_reader2','label_final','referent','evaluation','reason','reader1_id','reader2_id','boundary_verified','attitudes_verified','codebook_version'];
    for c in editable:
        if c in r:original[c]=r[c].astype(str).str.strip().to_numpy()
    d=original[original.phase.eq('confirmatory')].copy(); assert len(d),'No confirmatory events';
    for c in ['eligible','boundary_verified','attitudes_verified']:d[c]=d[c].str.lower();
    assert d.eligible.isin(['yes','no']).all(),'Every confirmatory event needs eligible=yes/no';
    assert d.reason.ne('').all(),'Provide reason/source justification for all confirmatory events';
    yes=d.eligible.eq('yes');assert d.loc[yes,'boundary_verified'].eq('yes').all() and d.loc[yes,'attitudes_verified'].eq('yes').all(),'Eligible events must have verified span and attitude/polarity';
    assert d.loc[yes,'label_final'].isin(LABELS+['unresolved']).all(),'Invalid or missing final label';assert d.loc[yes,'referent'].isin(list(AGG)+['other','unknown']).all(),'Invalid referent';
    for c in ['label_reader1','label_reader2']:assert d[c].isin(['']+LABELS+['unresolved']).all(),'Invalid reader label'
    table(d.groupby(['eligible','label_final','referent'],dropna=False).size().reset_index(name='n'),'T2_review_flow');overlap=d[(d.label_reader1!='')&(d.label_reader2!='')]; agreement={'overlap':len(overlap),'n_reader1_ids':d.reader1_id.replace('',np.nan).nunique(),'n_reader2_ids':d.reader2_id.replace('',np.nan).nunique()};
    if len(overlap):
        cats=LABELS+['unresolved'];a=overlap.label_reader1.to_numpy();b=overlap.label_reader2.to_numpy();agreement.update(raw_agreement=float(np.mean(a==b)),kappa=float(cohen_kappa_score(a,b,labels=cats)));mat=pd.crosstab(overlap.label_reader1,overlap.label_reader2).reindex(index=cats,columns=cats,fill_value=0);table(mat.reset_index(),'T2_agreement_matrix');rng=np.random.default_rng(SEED);groups=[np.flatnonzero(overlap.component_id.to_numpy()==g) for g in overlap.component_id.unique()];ks=[]
        for _ in range(2000):
            ix=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]);
            with warnings.catch_warnings():
                warnings.simplefilter('ignore'); k=cohen_kappa_score(a[ix],b[ix],labels=cats)
            if np.isfinite(k):ks.append(k)
        if ks:agreement['kappa_boot_interval']=np.quantile(ks,[.025,.975]).tolist()
    agreement['status']='two_reader_overlap' if len(overlap)>=min(100,len(d)) and agreement['n_reader1_ids'] and agreement['n_reader2_ids'] and (overlap.reader1_id.ne('') & overlap.reader2_id.ne('') & overlap.reader1_id.ne(overlap.reader2_id)).all() else 'provisional_review';dump(agreement,ROOT/'diagnostics'/'annotation_agreement.json');table(d,'reviewed_frozen_manifest','empirical');
    d=d[yes & d.referent.isin(AGG)].copy();
    cl=pd.read_csv(ROOT/'data'/'candidate_clauses.csv');cl=cl.merge(d[['event_id','sutta_id','nikaya','label_final','component_id']],on='event_id');table(cl,'verified_event_clauses','empirical');table(cl.groupby(['attitude','polarity','label_final']).agg(clauses=('event_id','size'),events=('event_id','nunique'),discourses=('sutta_id','nunique')).reset_index(),'T2_clause_counts');
    table(d.groupby(['descriptor','label_final']).size().reset_index(name='n'),'T2_label_counts');return d,agreement

def features(d,window=80,language='pali',unmasked=False,remove_cues=False,shuffle=False,seed=SEED):
    a=d.copy();rng=np.random.default_rng(seed)
    for side in ['left','right']:
        texts=[]
        for s in a[f'{side}_{language}_160']:
            tok=str(s).split(); tok=tok[-window:] if side=='left' else tok[:window];s=' '.join(tok)
            if not unmasked:s=mask(s) if language=='pali' else EN.sub(' FOCALMASK ',s)
            if remove_cues:s=re.sub(CUES[language],' ',s,flags=re.I)
            if shuffle:
                tok=s.split();rng.shuffle(tok);s=' '.join(tok)
            texts.append(s)
        a[side]=texts
    a['exact_formula']=a.pali_span.map(lambda x:' '.join(toks(x)));return a

class Encoder:
    def __init__(self,view):self.view=view;self.enc=OneHotEncoder(handle_unknown='ignore',sparse_output=True);self.blocks=[];self.cols=['attitude_set','polarity_1','polarity_2','polarity_3','descriptor','nikaya','referent']
    def fit(self,d):
        if 'exact' in self.view:self.cols+=['exact_formula']
        self.enc.fit(d[self.cols].astype(str)); sides=[]
        if self.view in ['left','right']:sides=[self.view]
        elif self.view in ['context','exact_context','word']:sides=['left','right']
        if 'exact' in self.view:sides+=['exact_formula']
        for side in sides:
            specs=[('word',(1,2),10000),('char',(3,5),15000)] if side!='exact_formula' else [('char',(3,5),15000)]
            if self.view=='word':specs=specs[:1]
            for analyzer,ng,cap in specs:
                # Rank by training document frequency, not total token frequency.
                # Vocabulary is deterministic: sort by descending df, then lexical order.
                kwargs=dict(analyzer=analyzer,ngram_range=ng,lowercase=True,norm='l2');
                if analyzer=='word':kwargs['token_pattern']=r'(?u)\b\w+\b'
                v=TfidfVectorizer(**kwargs); analyze=v.build_analyzer();df=Counter(t for s in d[side] for t in set(analyze(s))); vocab={t:i for i,(t,n) in enumerate(sorted(((t,n) for t,n in df.items() if n>=2),key=lambda p:(-p[1],p[0]))[:cap])}
                if vocab:
                    v=TfidfVectorizer(**kwargs,vocabulary=vocab);v.fit(d[side]);self.blocks.append((side,v))
        return self
    def transform(self,d):return hstack([self.enc.transform(d[self.cols].astype(str))]+[v.transform(d[s]) for s,v in self.blocks],format='csr')

def cell_predict(train,test,y,K,a=.5):
    pool=np.bincount(y,minlength=K)+a;pool=pool/pool.sum();counts={}
    for s,c in zip(train.descriptor,y):
        if s not in counts:counts[s]=np.zeros(K)
        counts[s][c]+=1
    return np.array([(counts[s]+a)/(counts[s].sum()+K*a) if s in counts else pool for s in test.descriptor])

def fit_view(train,test,y,K,view,seed,mode='discourse'):
    if view=='prevalence':
        p=np.bincount(y,weights=weights(train,mode),minlength=K);return np.tile(p,(len(test),1)),None,None,np.nan
    if view.startswith('cell'):return cell_predict(train,test,y,K,float(view.split('_')[1])),None,None,np.nan
    ss=splits(y,train.active_group,3,seed);scores=np.zeros(len(LAM));den=0
    # Build vocabulary on each inner-training fold once; never on validation text.
    for a,b in ss:
        tr,te=train.iloc[a],train.iloc[b];enc=Encoder(view).fit(tr);X=enc.transform(tr);V=enc.transform(te);w=weights(tr,mode);vw=weights(te,mode)
        for j,lam in enumerate(LAM):scores[j]+=np.sum(vw*loss(fit_lr(X,y[a],w,lam).predict_proba(V),y[b]))
        den+=1
    lam=LAM[np.argmin(scores/den)];enc=Encoder(view).fit(train);m=fit_lr(enc.transform(train),y,weights(train,mode),lam);return m.predict_proba(enc.transform(test)),enc,m,lam

def cv(d,views,seed=SEED,mode='discourse',substitution=False):
    y=d.y.to_numpy();K=len(set(y));g=d.active_group.to_numpy();ss=splits(y,g,5,seed);assert len(ss)>=3,'Fewer than three valid outer folds';pred={v:np.zeros((len(d),K)) for v in views};fold=np.zeros(len(d),int);tunes=[];sub=[];rng=np.random.default_rng(seed+11)
    for j,(a,b) in enumerate(tqdm(ss,desc=f'Outer CV {seed}',leave=False)):
        assert not set(g[a])&set(g[b]);tr,te=d.iloc[a],d.iloc[b];fold[b]=j
        for v in views:
            p,enc,m,lam=fit_view(tr,te,y[a],K,v,seed+j+1,mode);pred[v][b]=clip(p);tunes.append({'fold':j,'view':v,'lambda':lam,'seed':seed})
            if substitution and v=='context':
                lens=(te.left.str.split().str.len()+te.right.str.split().str.len()).to_numpy();
                for ii,(_,r) in enumerate(te.iterrows()):
                    valid=(te.active_group!=r.active_group)&(te.descriptor==r.descriptor)&(te.nikaya==r.nikaya)&(te.referent==r.referent)&(abs(lens-lens[ii])<=max(10,.25*lens[ii]));don=np.flatnonzero(valid)
                    if len(don):
                        draw=rng.choice(don,min(100,len(don)),replace=False);art=pd.concat([r.to_frame().T]*len(draw),ignore_index=True);art[['left','right']]=te.iloc[draw][['left','right']].to_numpy(); pp=clip(m.predict_proba(enc.transform(art)));sub.append({'event_id':r.event_id,'T':np.log2(clip(p)[ii,y[b[ii]]])-np.log2(pp[:,y[b[ii]]]).mean(),'n_donors':len(don),'n_draws':len(draw),'donor_ids':'|'.join(te.iloc[draw].event_id)})
    return pred,fold,pd.DataFrame(tunes),pd.DataFrame(sub)

def metric(p,y,w):
    chosen=p.argmax(1);rec=[]
    for k in range(p.shape[1]):
        ix=y==k;rec.append(float(np.sum(w[ix]*(chosen[ix]==k))/w[ix].sum()))
    return dict(log_loss_bits=np.sum(w*loss(p,y)),brier=np.sum(w*np.sum((p-np.eye(p.shape[1])[y])**2,axis=1)),balanced_accuracy=np.mean(rec),accuracy=np.sum(w*(chosen==y)))|{f'recall_{k}':v for k,v in enumerate(rec)}

def contrast(d,p0,p1,mode='discourse',seed=SEED):
    w=weights(d,mode);D=loss(p0,d.y.to_numpy())-loss(p1,d.y.to_numpy());g=d.active_group.to_numpy();strata=d.stratum.to_numpy() if d.groupby('active_group').stratum.nunique().max()==1 else None;lo,hi=boot_gain(D,w,g,2000,seed,strata);return dict(gain=np.sum(w*D),lo=lo,hi=hi,n=len(d),groups=len(set(g))),D

def empirical(path):
    d,agreement=load_review(path);desc=d.groupby(['descriptor','label_final']).size().unstack(fill_value=0);table(desc.reset_index(),'T2_formula_function');
    if len(desc):
        f,ax=plt.subplots(figsize=(max(7,len(desc.columns)*1.5),max(4,len(desc)*.45)));pro=desc.div(desc.sum(1),axis=0);im=ax.imshow(pro.values,aspect='auto',cmap='YlGnBu',vmin=0,vmax=1);ax.set_xticks(range(len(desc.columns)),desc.columns,rotation=20,ha='right');ax.set_yticks(range(len(desc)),desc.index,fontsize=8)
        for i,j in np.ndindex(desc.shape):ax.text(j,i,str(desc.iloc[i,j]),ha='center',va='center',color='white' if pro.iloc[i,j]>.65 else 'black',fontsize=9)
        f.colorbar(im,ax=ax,label='Within-formula proportion');ax.set_title('Reviewed formula–function association (counts in cells)');fig(f,'F2_formula_function')
    d=d[d.label_final.isin(LABELS)].copy();classes=[c for c in LABELS if (d.label_final==c).sum()>=10];status='confirmatory' if all(c in classes for c in LABELS[:3]) and agreement['status']=='two_reader_overlap' else 'provisional_or_exploratory';d=d[d.label_final.isin(classes)].reset_index(drop=True);d['y']=d.label_final.map({c:i for i,c in enumerate(classes)});d['active_group']=d.component_id
    if len(classes)<2 or d.sutta_id.nunique()<25 or d.active_group.nunique()<15:
        dump({'status':'descriptive_only','reason':'Insufficient independent discourse/component/class support','class_counts':d.label_final.value_counts().to_dict()},ROOT/'empirical'/'status.json');print('Predictive analysis not justified: descriptive results saved.');return
    dump({'status':status,'classes':classes,'n':len(d),'groups':d.component_id.nunique(),'discourses':d.sutta_id.nunique()},ROOT/'empirical'/'status.json');base=features(d);views=['prevalence','cell_0.5','cell_1','cell_2','formula','left','right','word','context','exact_formula','exact_context'];
    try:pred,fold,tune,sub=cv(base,views,substitution=True)
    except ValueError as ex:
        dump({'status':'descriptive_only','reason':str(ex)},ROOT/'empirical'/'status.json');print('Predictive analysis infeasible:',ex);return
    table(tune,'primary_tuning','empirical');w=weights(base);y=base.y.to_numpy();metrics=pd.DataFrame([{'view':v,**metric(p,y,w)} for v,p in pred.items()]);table(metrics,'T3_predictive_metrics');out=base[['event_id','sutta_id','component_id','label_final','descriptor','referent','nikaya','bundle','polarity']].copy();out['fold']=fold;out['weight']=w
    for v,p in pred.items():
        for k,c in enumerate(classes):out[f'{v}__{c}']=p[:,k]
    table(base.groupby('stratum').component_id.nunique().reset_index(name='components'),'T4_bootstrap_strata');summary,D=contrast(base,pred['formula'],pred['context']);out['gain_bits']=D;table(out,'out_of_fold_predictions','empirical');table(pd.DataFrame([summary]),'T3_primary_gain');
    rows=[]
    for v in ['left','right','word','context']:
        r,_=contrast(base,pred['formula'],pred[v]);rows.append({'analysis':v,**r})
    r,_=contrast(base,pred['exact_formula'],pred['exact_context']);rows.append({'analysis':'exact_formula_control',**r})
    # Same-formula ambiguity, weighted empirical optimal partition error.
    temp=base.assign(w=w);a=temp.groupby(['descriptor','label_final']).w.sum().unstack(fill_value=0);table(pd.DataFrame([{'formula_partition_error':1-a.max(axis=1).sum(),'n_cells':len(a)}]),'T2_partition_ambiguity')
    cell=base.groupby('descriptor').agg(events=('event_id','size'),discourses=('sutta_id','nunique'),functions=('label_final','nunique')).reset_index();table(cell,'T2_formula_cell_support')
    for field in ['bundle','polarity','nikaya']:
        for k,ix in base.groupby(field).indices.items():
            if len(ix):rows.append({'analysis':f'{field}={k}', 'gain':np.average(D[ix],weights=w[ix]),'lo':np.nan,'hi':np.nan,'n':len(ix),'groups':base.iloc[ix].component_id.nunique()})
    table(sub,'context_substitution','empirical');
    if len(sub):
        z=out.merge(sub,on='event_id');valid=len(z)>=30 and z.component_id.nunique()>=10;table(pd.DataFrame([{'recipients':len(z),'recipient_fraction':len(z)/len(out),'groups':z.component_id.nunique(),'distinct_donors':len(set('|'.join(z.donor_ids).split('|'))),'total_donor_draws':z.n_draws.sum(),'matched_gain':np.average(z.gain_bits,weights=z.weight),'full_gain':summary['gain'],'substitution_score':np.average(z['T'],weights=z.weight) if valid else np.nan,'status':'adequate' if valid else 'descriptive_only'}]),'T4_substitution_summary')
    # Required sensitivity refits; group variants merge development neighbours conservatively.
    cases=[('equal_event',{},None,'event',False),('window40',{'window':40},None,'discourse',False),('window160',{'window':160},None,'discourse',False),('unmasked',{'unmasked':True},None,'discourse',False),('english',{'language':'english'},None,'discourse',False),('cue_removed',{'remove_cues':True},None,'discourse',False),('token_shuffled',{'shuffle':True},None,'discourse',False),('group075',{},'group_075','discourse',False),('group095',{},'group_095','discourse',False),('exact_group',{},'group_exact','discourse',False),('duplicate_collapsed',{},None,'discourse',True)]
    # Original development component neighbors must not enter alternate-group analyses.
    manifest=pd.read_csv(ROOT/'data'/'candidate_events.csv',keep_default_na=False)
    for name,kw,group,mode,collapse in tqdm(cases,desc='Sensitivity refits'):
        b=features(d,**kw)
        if group:
            forbidden=set(manifest.loc[manifest.phase.eq('development'),group]);b=b[~b[group].isin(forbidden)].copy();b['active_group']=b[group]
        if collapse:b=b.sort_values('event_id').drop_duplicates('exact_window_id').copy()
        b=b.reset_index(drop=True)
        if set(b.y)!=set(y) or b.active_group.nunique()<15:rows.append({'analysis':name,'status':'insufficient support'});continue
        try:
            p,fo,tu,_=cv(b,['formula','context'],mode=mode);r,_=contrast(b,p['formula'],p['context'],mode);rows.append({'analysis':name,**r,'status':'ok'})
            table(pd.DataFrame({'event_id':b.event_id,'fold':fo,'gain':loss(p['formula'],b.y.to_numpy())-loss(p['context'],b.y.to_numpy())}),f'sensitivity_{name}','empirical')
        except ValueError as ex:rows.append({'analysis':name,'status':str(ex)})
    table(pd.DataFrame(rows),'T4_sensitivity');repeats=[{'seed':SEED,**summary}]
    for seed in tqdm(SPLIT_SEEDS[1:],desc='Repeated grouped splits'):
        try:p,fo,tu,_=cv(base,['formula','context'],seed=seed);r,_=contrast(base,p['formula'],p['context'],seed=seed);repeats.append({'seed':seed,**r});table(pd.DataFrame({'event_id':base.event_id,'fold':fo,'gain':loss(p['formula'],y)-loss(p['context'],y)}),f'repeat_{seed}','empirical')
        except ValueError as ex:repeats.append({'seed':seed,'status':str(ex)})
    table(pd.DataFrame(repeats),'T4_split_sensitivity')
    # Leave-one-component-out variation conditional on fitted predictions.
    loo=[]
    for g,ix in base.groupby('component_id').indices.items():
        keep=np.ones(len(base),bool);keep[ix]=False;loo.append({'component_id':g,'gain_without':np.average(D[keep],weights=w[keep]),'weight_removed':w[ix].sum()})
    table(pd.DataFrame(loo),'T4_leave_component_out')
    # Clipping sensitivity using saved clipped probabilities can assess higher thresholds only.
    table(pd.DataFrame([{'epsilon':eps,'gain':np.sum(w*(-np.log2(clip(pred['formula'],eps)[np.arange(len(y)),y])+np.log2(clip(pred['context'],eps)[np.arange(len(y)),y])))} for eps in [1e-6,1e-5,1e-4,1e-3]]),'T4_clipping')
    for v in ['formula','context']:
        p=pred[v];cm=confusion_matrix(y,p.argmax(1),labels=np.arange(len(classes)),sample_weight=w);table(pd.DataFrame(cm,index=classes,columns=classes).rename_axis('true').reset_index(),f'T3_confusion_{v}');cal=[]
        for k,c in enumerate(classes):
            bins=np.minimum((p[:,k]*10).astype(int),9)
            for j in range(10):
                ix=bins==j
                if ix.sum()>=5:cal.append({'class':c,'bin':j,'n':int(ix.sum()),'mean_probability':np.average(p[ix,k],weights=w[ix]),'observed':np.average(y[ix]==k,weights=w[ix])})
        cdf=pd.DataFrame(cal);table(cdf,f'T3_calibration_{v}');
        if len(cdf):
            f,ax=plt.subplots(figsize=(5,5));ax.plot([0,1],[0,1],ls='--',color='gray');
            for c,b in cdf.groupby('class'):ax.plot(b.mean_probability,b.observed,marker='o',label=c)
            ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted probability',ylabel='Observed proportion',title=f'Calibration: {v}');ax.legend(frameon=False,fontsize=8);fig(f,f'F3_calibration_{v}')
    close=base.assign(gain_bits=D).sort_values('gain_bits');selected=[]
    for reason,b in [('lowest_gain',close),('highest_gain',close.iloc[::-1])]:
        z=b.drop_duplicates('sutta_id').head(5).copy();z['selection']=reason;selected.append(z)
    for desc,b in base.assign(gain_bits=D).groupby('descriptor'):
        if b.label_final.nunique()>1:
            for c,z in b.groupby('label_final'):
                z=z.sort_values('event_id').drop_duplicates('sutta_id').head(5).copy();z['selection']='same_formula_contrast';selected.append(z)
    cases=pd.concat(selected,ignore_index=True);table(cases[['selection','event_id','sutta_id','segment_ids','pali_span','english_span','label_final','descriptor','reason','source_url','gain_bits']],'T5_close_reading_cases');
    rr=pd.DataFrame(rows);rr=rr[rr.gain.notna()&rr.lo.notna()];
    if len(rr):
        f,ax=plt.subplots(figsize=(8,max(4,.38*len(rr)+1)));pos=np.arange(len(rr));ax.errorbar(rr.gain,pos,xerr=np.vstack([np.maximum(0,rr.gain-rr.lo),np.maximum(0,rr.hi-rr.gain)]),fmt='o',color=PAL[0],ecolor=PAL[2],capsize=3);ax.axvline(0,color='gray',ls='--');ax.set_yticks(pos,rr.analysis);ax.invert_yaxis();ax.set(xlabel='Gain (bits), component bootstrap interval',title='Contextual predictive gain and robustness');fig(f,'F4_sensitivity_forest')
    f,ax=plt.subplots(figsize=(8,4));b=metrics.sort_values('log_loss_bits');ax.barh(b.view,b.log_loss_bits,color=[PAL[2] if v=='context' else PAL[0] for v in b.view]);ax.invert_yaxis();ax.set(xlabel='Held-out log loss (bits)',title='Comparative predictive performance');fig(f,'F3_predictive_comparison');print('Reviewed empirical analysis complete:',status)


def export_zip():
    dest=ROOT.parent/(ROOT.name+'_outputs.zip');tmp=dest.with_suffix('.tmp');import zipfile
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(ROOT.rglob('*')):
            if p.is_file() and p.suffix not in ['.parquet','.tmp']:
                z.write(p,p.relative_to(ROOT.parent))
    tmp.replace(dest);print('Output archive:',dest.resolve());return dest

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['prepare','simulate','empirical','all'],default='all');p.add_argument('--out',default='beyond_formula_run');p.add_argument('--revision');p.add_argument('--local-parquet');p.add_argument('--reviewed');p.add_argument('--reps',type=int,default=100);p.add_argument('--leak-reps',type=int,default=100);p.add_argument('--noise-reps',type=int,default=0);args=p.parse_args(argv);setup(args.out);dump({'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'seed':SEED,'args':vars(args)},ROOT/'diagnostics'/'run_config.json')
    try:
        if args.stage in ['prepare','all']:
            if not (ROOT/'review'/'review_template.csv').exists():prepare(args.revision,args.local_parquet)
            else:print('Reusing frozen review manifest; choose a new --out for a fresh extraction.')
        if args.stage in ['simulate','all']:simulate(args.reps,args.leak_reps,args.noise_reps)
        if args.stage=='empirical' or (args.stage=='all' and args.reviewed):
            if not args.reviewed:raise ValueError('Supply --reviewed reviewed.csv')
            empirical(args.reviewed)
        elif args.stage=='all':print('Empirical modelling awaits reviewed labels. This is expected.')
    finally:export_zip()

if __name__=='__main__':main()

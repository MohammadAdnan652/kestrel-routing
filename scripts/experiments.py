"""Model variants tried on the Apr-Jun 2026 holdout. Usage: python scripts/experiments.py (expects data/ in repo root)"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd, numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import OneHotEncoder
from kestrel.preprocess import *
tr=pd.read_csv('data/train.csv').merge(pd.read_csv('data/resolution_log.csv'),on='request_id')
tr['final']=tr.final_team.map(canon_team); tr['c']=tr.request_text.map(clean_text); tr['v']=tr.c.map(is_vague)
fit=tr.created_at_ist<'2026-04-01'; A,B=tr[fit],tr[~fit]
def run(name, ngram=(1,3), C=4, meta=True, analyzer='word', drop_vague_train=False, model='lr', min_df=2):
    a=A[~A.v] if drop_vague_train else A
    vec=TfidfVectorizer(ngram_range=ngram,min_df=min_df,sublinear_tf=True,analyzer=analyzer)
    Xa=vec.fit_transform(a.c); Xb=vec.transform(B.c)
    if meta:
        o=OneHotEncoder(handle_unknown='ignore'); cols=['product_family','channel','warranty_status']
        Xa=sparse.hstack([Xa,o.fit_transform(a[cols])]).tocsr(); Xb=sparse.hstack([Xb,o.transform(B[cols])]).tocsr()
    clf=LogisticRegression(C=C,max_iter=3000) if model=='lr' else LinearSVC(C=C)
    clf.fit(Xa,a.final); p=clf.predict(Xb)
    acc=(p==B.final).mean(); nv=(p[~B.v.values]==B.final[~B.v].values).mean(); vv=(p[B.v.values]==B.final[B.v].values).mean()
    print(f'{name:35s} all {acc:.4f}  nonvague {nv:.4f}  vague {vv:.4f}')
    return p
run('base')
run('C=1',C=1); run('C=20',C=20); run('C=100',C=100)
run('no meta',meta=False)
run('ngram 1-2',ngram=(1,2)); run('ngram 1-4',ngram=(1,4))
run('char 2-5',analyzer='char_wb',ngram=(2,5))
run('drop vague train',drop_vague_train=True)
run('svm C=0.5',model='svm',C=0.5)

# copy-the-bot: train on the bot's labels instead of outcomes
A=A.assign(bot=A.team_label.map(canon_team)); B=B.assign(bot=B.team_label.map(canon_team))
vec=TfidfVectorizer(ngram_range=(1,3),min_df=2,sublinear_tf=True); clf=LogisticRegression(C=4,max_iter=3000)
clf.fit(vec.fit_transform(A.c),A.bot); p=clf.predict(vec.transform(B.c))
print(f'{"copy-the-bot (target=team_label)":35s} vs bot labels {(p==B.bot).mean():.4f}  vs outcomes {(p==B.final).mean():.4f}')

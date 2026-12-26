"""Educational benchmark; emits aggregate results, never SMS text."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata
import zipfile
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn import __version__ as sklearn_version

SHA256="1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"
URL="https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
URL_RE=re.compile(r"(?:https?://|www\.)\S+", re.I)
EMAIL_RE=re.compile(r"\b[^\s@]+@[^\s@]+\.[^\s@]+\b")
DIGIT_RE=re.compile(r"\d+")
WORD_RE=re.compile(r"[^\W\d_]{5,}", re.UNICODE)

def normalize(text):
    text=unicodedata.normalize("NFKC",text).casefold()
    text=URL_RE.sub(" urlplaceholder ", text)
    text=EMAIL_RE.sub(" emailplaceholder ", text)
    text=DIGIT_RE.sub(" digitplaceholder ", text)
    return " ".join(re.findall(r"\w+", text, re.UNICODE))

def read_sms(path: Path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA256:
        raise ValueError("Official archive SHA256 mismatch")
    texts, labels=[],[]
    with zipfile.ZipFile(path) as z:
        with z.open("SMSSpamCollection") as f:
            for row in f:
                row=row.decode("utf-8").rstrip("\r\n")
                if not row.strip(): continue
                label, sep, msg=row.partition("\t")
                if label not in {"ham","spam"} or not sep or not msg:
                    raise ValueError("Invalid input row")
                texts.append(msg)
                labels.append(label=="spam")
    return np.asarray(texts,dtype=object),np.asarray(labels,dtype=int)

class DSU:
    def __init__(self,n): self.parent=list(range(n))
    def find(self,i):
        while self.parent[i]!=i:
            self.parent[i]=self.parent[self.parent[i]]
            i=self.parent[i]
        return i
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b: self.parent[max(a,b)]=min(a,b)

def group_messages(texts):
    keys=[normalize(s) for s in texts]
    ds=DSU(len(keys))
    representative={}
    for i,key in enumerate(keys):
        if key in representative: ds.union(i,representative[key])
        else: representative[key]=i
    reps=np.array([i for key,i in representative.items() if len(key)>=20], dtype=int)
    if len(reps)>1:
        sub=[keys[i] for i in reps]
        # binary trigram vectors, normalized L2. Counts fitted across messages
        # only for grouping; no grouping features enter any predictive model.
        from sklearn.preprocessing import normalize as l2_normalize
        mats=l2_normalize(CountVectorizer(analyzer="char",ngram_range=(3,3),binary=True,dtype=np.float64).fit_transform(sub))
        lens=np.asarray([len(s) for s in sub])
        for start in range(0,len(reps),256):
            stop=min(start+256,len(reps))
            sim=(mats[start:stop]@mats.T).tocoo()
            for a,j,val in zip(sim.row,sim.col,sim.data):
                i=start+a
                if i<j and val>=0.90-1e-12 and min(lens[i],lens[j])>=0.80*max(lens[i],lens[j]):
                    ds.union(int(reps[i]),int(reps[j]))
    return np.asarray([ds.find(i) for i in range(len(keys))]), len(representative)

def split_groups(y,g):
    folds=[v for _,v in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)),y,g)]
    tr=np.sort(np.concatenate(folds[2:])); va=folds[1]; te=folds[0]
    sets=[set(g[x]) for x in (tr,va,te)]
    if any(a&b for i,a in enumerate(sets) for b in sets[i+1:]):
        raise RuntimeError("Group overlap")
    if len(set(np.concatenate([tr,va,te])))!=len(y):
        raise RuntimeError("Split coverage failure")
    return tr,va,te

def stress(text):
    m=WORD_RE.search(text)
    if m is None: return text
    i=m.start()+1
    if text[i]==text[i+1]: return text
    return text[:i]+text[i+1]+text[i]+text[i+2:]

def vector(kind):
    return TfidfVectorizer(analyzer=kind,ngram_range=(1,2) if kind=="word" else (3,5), min_df=2,sublinear_tf=True)
def models():
    return {
        "majority":DummyClassifier(strategy="most_frequent"),
        "word":Pipeline([("tfidf",vector("word")),("lr",LogisticRegression(C=4,max_iter=1000,random_state=42))]),
        "word_char":Pipeline([("tfidf",FeatureUnion([("word",vector("word")),("char",vector("char"))])),("lr",LogisticRegression(C=4,max_iter=1000,random_state=42))]),
    }
def metrics(y,p):
    pred=p>=0.5
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"macro_f1":float(f1_score(y,pred,average="macro",zero_division=0)),
            "spam_precision":float(precision_score(y,pred,zero_division=0)),
            "spam_recall":float(recall_score(y,pred,zero_division=0)),
            "average_precision":float(average_precision_score(y,p)),
            "ham_false_positive_rate":float(fp/(tn+fp)),
            "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}
def run(path):
    x,y=read_sms(path)
    g,norm_unique=group_messages(x)
    tr,va,te=split_groups(y,g)
    result={"dataset_sha256":SHA256,"sklearn":sklearn_version,"n":len(y),
            "labels":{"ham":int((1-y).sum()),"spam":int(y.sum())},
            "normalized_unique":norm_unique,"groups":len(set(g)),
            "conflicting_label_groups":len(set(g[y==0])&set(g[y==1])),
            "split":{name:{"n":len(idx),"spam":int(y[idx].sum()),"groups":len(set(g[idx]))}
                for name,idx in [("train",tr),("validation",va),("test",te)]},
            "models":{}}
    sx=np.asarray([stress(s) for s in x[te]],dtype=object)
    result["stress_changed_test_rows"]=int(np.sum(sx!=x[te]))
    for name,model in models().items():
        model.fit(x[tr].reshape(-1,1) if name=="majority" else x[tr],y[tr])
        def predict(z): return model.predict_proba(z.reshape(-1,1) if name=="majority" else z)[:,1]
        result["models"][name]={"validation":metrics(y[va],predict(x[va])),"test_clean":metrics(y[te],predict(x[te])),"test_stress":metrics(y[te],predict(sx))}
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists() or args.out.is_symlink():
        p.error("--out already exists; choose a new filename")
    result=run(args.archive)
    try:
        with args.out.open("x",encoding="utf-8") as f:
            f.write(json.dumps(result,indent=2)+"\n")
    except FileExistsError:
        p.error("--out already exists; choose a new filename")
    print(json.dumps(result,indent=2))

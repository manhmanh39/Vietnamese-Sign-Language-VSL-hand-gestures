#!/usr/bin/env python3
"""Char+word retrieval ensemble for transcript-disjoint Vietnamese text-to-gloss."""

import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

ROOT=Path(__file__).resolve().parents[2]
MANIFEST=ROOT/'adapters/trivis_sequence/v3/trivis_text_sign_v3_manifest.csv'
OUT=ROOT/'research_reports/text_to_sign_v3/char_word_retrieval_reranker.json'


def metrics(predicted,actual):
    exact=sum(p==a for p,a in zip(predicted,actual));precision=recall=0.0
    for p,a in zip(predicted,actual):
        ps=set(str(p).split(' | '));aa=set(str(a).split(' | '));precision+=len(ps&aa)/len(ps) if ps else 0;recall+=len(ps&aa)/len(aa) if aa else 0
    n=len(actual)
    return {'exact_sequence_accuracy':round(exact/n,6),'exact_matches':exact,'samples':n,'mean_set_precision':round(precision/n,6),'mean_set_recall':round(recall/n,6)}


def main():
    frame=pd.read_csv(MANIFEST);train=frame[frame.split_v3=='train'].drop_duplicates(subset=['normalized_transcript']).copy();val=frame[frame.split_v3=='validation'].copy();test=frame[frame.split_v3=='test'].copy()
    char=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2);char.fit(train.normalized_transcript);train_char=char.transform(train.normalized_transcript);val_char=char.transform(val.normalized_transcript);test_char=char.transform(test.normalized_transcript)
    word=TfidfVectorizer(analyzer='word',ngram_range=(1,2),min_df=2);word.fit(train.normalized_transcript);train_word=word.transform(train.normalized_transcript);val_word=word.transform(val.normalized_transcript);test_word=word.transform(test.normalized_transcript)
    cn=NearestNeighbors(n_neighbors=1,metric='cosine',algorithm='brute').fit(train_char);wn=NearestNeighbors(n_neighbors=1,metric='cosine',algorithm='brute').fit(train_word)

    cd,ci=cn.kneighbors(val_char,return_distance=True);wd,wi=wn.kneighbors(val_word,return_distance=True)
    td,ti=cn.kneighbors(test_char,return_distance=True);twd,twi=wn.kneighbors(test_word,return_distance=True)

    actual_val=val.normalized_gloss_sequence.astype(str).tolist();actual_test=test.normalized_gloss_sequence.astype(str).tolist()
    sweep=[]
    for threshold in (0.55,0.60,0.65,0.70,0.72,0.75):
        pred=[]
        for j,(cdi,wdi) in enumerate(zip(cd[:,0],wd[:,0])):
            cs=1-float(cdi);ws=1-float(wdi);score=max(cs,ws)
            if score>=threshold:
                pred.append(str(train.iloc[int(ci[j,0] if cs>=ws else wi[j,0])].normalized_gloss_sequence))
            else:pred.append('')
        supported=sum(bool(p) for p in pred);metrics_result=metrics([p for p in pred if p],[actual_val[i] for i,p in enumerate(pred) if p]) if supported else {'exact_sequence_accuracy':0.0,'exact_matches':0,'samples':0,'mean_set_precision':0.0,'mean_set_recall':0.0}
        sweep.append({'threshold':threshold,'coverage':round(supported/len(val),6),**metrics_result,'supported_samples':supported,'samples':len(val)})
    selected=max(sweep,key=lambda x:(0.5*x['exact_sequence_accuracy']+0.5*x['coverage'],x['coverage']))
    threshold=selected['threshold'];test_pred=[]
    for j,(cdi,wdi) in enumerate(zip(td[:,0],twd[:,0])):
        cs=1-float(cdi);ws=1-float(wdi);score=max(cs,ws)
        test_pred.append(str(train.iloc[int(ti[j,0] if cs>=ws else twi[j,0])].normalized_gloss_sequence) if score>=threshold else '')
    supported=sum(bool(p) for p in test_pred);test_metrics=metrics([p for p in test_pred if p],[actual_test[i] for i,p in enumerate(test_pred) if p]) if supported else {'exact_sequence_accuracy':0.0,'exact_matches':0,'samples':0,'mean_set_precision':0.0,'mean_set_recall':0.0}
    result={'architecture':'char+word TF-IDF nearest-neighbor reranker','selection_policy':'validation only','validation_sweep':sweep,'selected_threshold':threshold,'test':{'coverage':round(supported/len(test),6),'supported_samples':supported,'samples':len(test),**test_metrics}}
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

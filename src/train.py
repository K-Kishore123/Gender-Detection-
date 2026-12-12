"""Train a character n-gram baseline from a CSV with name,label columns."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

def main():
    p=argparse.ArgumentParser(); p.add_argument("--csv",default="data/names.csv"); p.add_argument("--model",default="models/name_label_model.joblib"); a=p.parse_args()
    df=pd.read_csv(a.csv).dropna(subset=["name","label"])
    df["name"]=df["name"].astype(str).str.strip().str.lower()
    if df["label"].nunique()<2 or len(df)<10: raise SystemExit("Need at least 10 rows and 2 label classes.")
    Xtr,Xte,ytr,yte=train_test_split(df.name,df.label,test_size=.2,random_state=42,stratify=df.label)
    model=Pipeline([("char_tfidf",TfidfVectorizer(analyzer="char",ngram_range=(2,5), min_df=1)),("classifier",LogisticRegression(max_iter=1000,class_weight="balanced"))])
    model.fit(Xtr,ytr); print(classification_report(yte,model.predict(Xte),zero_division=0))
    out=Path(a.model); out.parent.mkdir(parents=True,exist_ok=True); joblib.dump(model,out); print("Saved:",out)
if __name__=="__main__": main()

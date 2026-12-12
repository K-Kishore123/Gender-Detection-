"""Predict a dataset label association for a supplied name."""
import argparse, joblib
def main():
    p=argparse.ArgumentParser(); p.add_argument("--name",required=True); p.add_argument("--model",default="models/name_label_model.joblib"); a=p.parse_args()
    model=joblib.load(a.model); probs=model.predict_proba([a.name.strip().lower()])[0]
    print("Dataset label association (not a person's gender):")
    for label,prob in sorted(zip(model.classes_,probs),key=lambda x:x[1],reverse=True): print(f"{label}: {prob:.3f}")
if __name__=="__main__": main()

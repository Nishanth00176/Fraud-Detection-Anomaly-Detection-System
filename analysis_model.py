import math
import random
import statistics as st

def split(rows, seed=42):
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    n = int(len(rows)*0.8)
    return rows[:n], rows[n:]

def fit_logistic(X, y, steps=700, rate=0.08):
    means = [st.mean(col) for col in zip(*X)]
    scales = [st.pstdev(col) or 1 for col in zip(*X)]
    Z = [[(v-m)/s for v,m,s in zip(row,means,scales)] for row in X]
    w = [0.0]*(len(means)+1)
    for _ in range(steps):
        grad = [0.0]*len(w)
        for row, target in zip(Z,y):
            x = [1.0]+row
            z = max(-40,min(40,sum(a*b for a,b in zip(w,x))))
            error = 1/(1+math.exp(-z))-target
            for j,v in enumerate(x): grad[j] += error*v
        w = [a-rate*g/len(Z) for a,g in zip(w,grad)]
    return means,scales,w

def predict(model, X):
    means,scales,w = model
    result = []
    for row in X:
        z = w[0]+sum(a*(v-m)/s for a,v,m,s in zip(w[1:],row,means,scales))
        result.append(1/(1+math.exp(-max(-40,min(40,z)))))
    return result

def metrics(y, probs):
    pred = [int(p>=0.5) for p in probs]
    tp=sum(a==1 and b==1 for a,b in zip(y,pred))
    fp=sum(a==0 and b==1 for a,b in zip(y,pred))
    fn=sum(a==1 and b==0 for a,b in zip(y,pred))
    tn=len(y)-tp-fp-fn
    precision=tp/(tp+fp) if tp+fp else 0
    recall=tp/(tp+fn) if tp+fn else 0
    return {"accuracy":round((tp+tn)/len(y),3),"precision":round(precision,3),"recall":round(recall,3),"f1":round(2*precision*recall/(precision+recall),3) if precision+recall else 0,"confusion_TN_FP_FN_TP":(tn,fp,fn,tp)}

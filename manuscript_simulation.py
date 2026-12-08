"""Controlled synthetic benchmark; no real LLM calls or field-data claims."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(parents=True, exist_ok=True)
SPEEDS = np.array([6000., 9000., 12000., 15000.])
POLICIES = ['Fixed capability', 'Scalar health', 'Physical point', 'Physical envelope']

def response(k, damage, rpm, force, k2=2.0e7, damping=1.0, gamma=2.8, gain=130., exponent=1.4, floor=15.):
    """Steady-state tool-side RMS displacement of a two-mass surrogate, in um."""
    omega = 2*np.pi*np.asarray(rpm)/60
    k1 = 1.1e7*np.asarray(k)
    c1, c2 = 150*damping, 220*damping
    def transfer(w):
        z11 = k1-4*w*w+1j*c1*w
        z12 = -k1-1j*c1*w
        z22 = k1+k2-12*w*w+1j*(c1+c2)*w
        return z22/(z11*z22-z12*z12)
    a1 = np.abs(transfer(omega))*np.asarray(force)
    # Fault severity modulates a separate excitation component; it is not a hazard rate.
    a2 = np.abs(transfer(gamma*omega))*(floor+gain*np.asarray(damage))*(np.asarray(rpm)/9000)**exponent
    return 1e6*np.sqrt((a1*a1+a2*a2)/2)

def features(k,d,r,f):
    h = .5*np.asarray(k)+.5*(1-np.asarray(d))
    return np.column_stack([np.ravel(h),np.ravel(r),np.ravel(f)])

def fit_scalar(model=None):
    rng=np.random.default_rng(3001)
    n=12000
    k=rng.uniform(.45,1.10,n); d=rng.uniform(0,1.,n)
    r=rng.choice(SPEEDS,n); f=rng.uniform(60,180,n)
    y=response(k,d,r,f,**(model or {}))
    class ScalarRegressor:
        def basis(self,X):
            a=(X[:,0]-.6)/.4; b=(X[:,1]-10500)/4500; c=(X[:,2]-120)/60
            return np.column_stack([a**i*b**j*c**z for i in range(7) for j in range(7-i) for z in range(7-i-j)])
        def fit(self,X,y):
            self.coef=np.linalg.lstsq(self.basis(X),np.log(y),rcond=1e-8)[0]
        def predict(self,X): return np.exp(np.clip(self.basis(X)@self.coef,-5,8))
    reg=ScalarRegressor()
    reg.fit(features(k,d,r,f),y)
    return reg

def capability_status(k,d,force,limit,age_min=0.,version='v1',expected_version='v1'):
    """Inclusive domain; unavailable is an input/record failure, not inadmissibility."""
    values=np.asarray([k,d,force,limit,age_min],dtype=float)
    if not np.all(np.isfinite(values)): return 'unavailable'
    if not (.45<=k<=1.10 and 0<=d<=1 and 60<=force<=180 and limit>0 and 0<=age_min<=1): return 'unavailable'
    if version != expected_version: return 'unavailable'
    return 'available'

def estimate_candidates(reg, policy, k,d,force, radius, model=None):
    model=model or {}
    if policy=='Fixed capability': return response(1.,0.,SPEEDS,force,**model)
    if policy=='Scalar health': return reg.predict(features(np.full(4,k),np.full(4,d),SPEEDS,np.full(4,force)))
    if policy=='Physical point': return response(k,d,SPEEDS,force,**model)
    vals=[]
    for a in [-1,0,1]:
        for b in [-1,0,1]:
            vals.append(response(np.clip(k+a*radius,.45,1.1),np.clip(d+b*radius,0,1),SPEEDS,force,**model))
    return np.max(vals,axis=0)

def episode(reg,seed,policy,noise=.04,mismatch=0.,truth_model=None,evaluator_model=None):
    rng=np.random.default_rng(seed)
    true_k=rng.uniform(.62,.98,2); true_d=rng.uniform(.02,.65,2)
    jobs=[(rng.uniform(60,180),rng.uniform(8,16),rng.choice([2.,4.,8.,12.]),i*3.,i*3.+rng.uniform(25,45)) for i in range(24)]
    obs_noise=rng.normal(0,noise,(24,2,2))
    # Shared noise in every policy; accepted jobs update the resource states sequentially.
    free=np.zeros(2); violations=0; accepted=0; qualified=0; late=0.; makespan=0.; traces=[]; now=0.; calls=0; unavailable=0
    for j,(force,base,limit,release,due) in enumerate(jobs):
        now=max(now,release,float(np.min(free)))
        candidates=[]
        for i in range(2):
            if free[i]>now+1e-9: continue
            kh=np.clip(true_k[i]+obs_noise[j,i,0],.45,1.1)
            dh=np.clip(true_d[i]+obs_noise[j,i,1],0,1)
            calls+=1
            if capability_status(kh,dh,force,limit) == 'unavailable':
                unavailable+=1
                continue
            pred=estimate_candidates(reg,policy,kh,dh,force,1.5*noise,evaluator_model)
            for z,rpm in enumerate(SPEEDS):
                duration=base*9000/rpm
                finish=now+duration
                if pred[z]<=limit:
                    candidates.append((finish+2*max(0,finish-due),finish,i,z,float(pred[z])))
        if not candidates:
            traces.append({'job':j,'status':'deferred'})
            continue
        _,finish,i,z,pred=min(candidates)
        actual=float(response(true_k[i],true_d[i],SPEEDS[z],force,k2=2e7*(1+mismatch),damping=1-mismatch/2,**(truth_model or {})))
        passed=actual<=limit
        accepted+=1; qualified+=int(passed); violations+=int(not passed)
        late+=max(0,finish-due); free[i]=finish; makespan=max(makespan,finish)
        traces.append({'job':j,'machine':i,'rpm':float(SPEEDS[z]),'predicted_um':pred,'actual_um':actual,'limit_um':float(limit),'qualified':bool(passed),'finish_min':float(finish)})
        # Explicitly assumed inter-task drift; not identified from the author's bearing data.
        duration=base*9000/SPEEDS[z]
        stress=(force/120)**1.3*(SPEEDS[z]/9000)**1.2
        true_k[i]=max(.5,true_k[i]-.00018*duration*stress)
        true_d[i]=min(.9,true_d[i]+.00028*duration*stress)
    return {'qualified_per_requested':qualified/24,'accepted_per_requested':accepted/24,
            'violations_per_accepted':violations/accepted if accepted else 0.,
            'violations_per_requested':violations/24,'total_tardiness_min':late,
            'makespan_min':makespan,'accepted':accepted,'qualified':qualified,'capability_calls':calls,'unavailable':unavailable,'traces':traces}

def aggregate(runs,key):
    a=np.array([x[key] for x in runs]); return {'mean':float(a.mean()),'ci95':float(1.96*a.std(ddof=1)/np.sqrt(len(a)))}

def main():
    reg=fit_scalar()
    all_results={}; raw={}
    settings=[('nominal',.04,0.,{},{}),('noiseless',0.,0.,{},{}),('mismatch',.04,.15,{},{}),('high_noise',.08,0.,{},{})]
    for key,params in [('gain65',{'gain':65.}),('gain195',{'gain':195.}),('gamma24',{'gamma':2.4}),('gamma32',{'gamma':3.2}),('exponent0',{'exponent':0.}),('exponent28',{'exponent':2.8}),('floor0',{'floor':0.})]:
        settings.append((key+'_unmodeled',.04,0.,params,{}))
        settings.append((key+'_matched',.04,0.,params,params))
    for scenario,noise,mismatch,truth_model,evaluator_model in settings:
        current_reg=fit_scalar(evaluator_model) if evaluator_model else reg
        all_results[scenario]={}; raw[scenario]={}
        for policy in POLICIES:
            runs=[episode(current_reg,10000+s,policy,noise,mismatch,truth_model,evaluator_model) for s in range(80)]
            raw[scenario][policy]=[{k:v for k,v in x.items() if k!='traces'} for x in runs]
            all_results[scenario][policy]={key:aggregate(runs,key) for key in ['qualified_per_requested','accepted_per_requested','violations_per_accepted','violations_per_requested','total_tardiness_min','makespan_min']}
        print('Completed',scenario,flush=True)
    (OUT/'results.json').write_text(json.dumps(all_results,indent=2),encoding='utf-8')
    (OUT/'episode_metrics.json').write_text(json.dumps(raw,indent=2),encoding='utf-8')
    (OUT/'scenario_parameters.json').write_text(json.dumps([{'scenario':s,'noise':n,'mismatch':m,'truth_model':t,'evaluator_model':e} for s,n,m,t,e in settings],indent=2),encoding='utf-8')
    checks=[capability_status(.45,0,60,2),capability_status(1.1,1,180,12,age_min=1),capability_status(.44,.1,100,2),capability_status(.8,.1,100,2,age_min=1.001),capability_status(.8,.1,100,float('nan')),capability_status(.8,.1,100,2,version='old')]
    assert checks==['available','available','unavailable','unavailable','unavailable','unavailable']
    (OUT/'availability_audit.json').write_text(json.dumps({'boundary_checks':checks,'counts':{s:{p:{'calls':sum(x['capability_calls'] for x in rr),'unavailable':sum(x['unavailable'] for x in rr)} for p,rr in ps.items()} for s,ps in raw.items()}},indent=2),encoding='utf-8')
    paired={}
    for base in POLICIES[:-1]:
        paired[base]={}
        for key in ['qualified_per_requested','violations_per_requested']:
            diff=[a[key]-b[key] for a,b in zip(raw['nominal']['Physical envelope'],raw['nominal'][base])]
            paired[base][key]=aggregate([{key:x} for x in diff],key)
    (OUT/'paired_differences.json').write_text(json.dumps(paired,indent=2),encoding='utf-8')
    (OUT/'example_trace.json').write_text(json.dumps(episode(reg,10000,'Physical envelope'),indent=2),encoding='utf-8')
    speed=np.linspace(5000,16000,400)
    curves={'rpm':speed.tolist(),'A':response(.62,.12,speed,100).tolist(),'B':response(.92,.42,speed,100).tolist()}
    (OUT/'response_curves.json').write_text(json.dumps(curves),encoding='utf-8')
    print(json.dumps(all_results['nominal'],indent=2))
    print('PAIRED',json.dumps(paired))

if __name__=='__main__': main()

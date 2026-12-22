from pathlib import Path
import os,time,sys,json
os.environ['SWANLAB_API_KEY']=(Path.home()/'.nlp_swan_token').read_text().strip()
import swanlab
arm,seed=sys.argv[1:]
p=Path('runs/E2')/(arm+'-'+seed)
run=swanlab.init(project='Mandarin-Prosody',experiment_name='E2-RF8-'+arm+'-'+seed,mode='cloud',config=dict(seed=int(seed),variant=arm,epochs=0 if arm=="0" else 2,beta=.1,lr=.0001,aux_weight=0. if arm in "DEFGHRS" else 0,w_multiscale=0.,w_pronunciation=0.),settings=swanlab.Settings(probe=dict(hardware=False,runtime=False,requirements=False,conda=False,git=False,monitor=False),on_online_error='raise'))
n=0
for _ in range(5400):
    if (p/'curve.jsonl').exists():
        for line in (p/'curve.jsonl').read_text().splitlines()[n:]:
            try:d=json.loads(line)
            except ValueError:break
            step=d.pop('step')
            swanlab.log(dict(d,update=step))
            n+=1
            if 'test_nll' in d:
                swanlab.finish()
                (p/'synced').touch()
                sys.exit()
    if (p/'deadline').exists() or (p/'failed').exists():break
    time.sleep(10)
swanlab.finish()





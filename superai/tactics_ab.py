"""Controlled replay-backed tactical ablation, restricted to already used training seeds."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import uuid

import arena
import benchmark
from duel import RUNS, brief, digest, write
from ice_runner import OUT, load, opponent, validate
from match_slots import run


def main():
    actor=arena.RUNTIME/'ice-tactics.exe'
    root=RUNS/'tactics-checks'/uuid.uuid4().hex[:10]
    def trial(seed):
        source,=(OUT/'games').glob(f'demo-0-{seed}-*/result.json')
        before=validate(source.parent,load(source),{})
        assert before['role']=='demo' and before['map']=='ice'
        folder=root/str(seed)
        args=['--book',source.parent/'sample.book','--rollout',folder/'steps.dat','--choice',folder/'choice.txt']
        bot=dict(bot='Iraq',exe=actor,args=args,side=6)
        result=run(folder,bot,opponent(before,None),'ice',seed,before['swap'],verify=True,timeout=1200)
        if (result['fault'] or not result['verified'] or
            (before['enemy'].startswith('brutal-') and not result.get('nativeBrutalVerified')) or
            (folder/'choice.txt').read_text()!=(source.parent/'choice.txt').read_text()):
            raise ValueError(f'Failed tactical check {folder}')
        row=dict(**brief(result),seed=seed,swap=before['swap'],opening=before['opening'],
                 previous=before['score'],enemy=before['enemy'],actor=digest(actor),
                 evidence=benchmark._evidence(folder))
        write(folder/'result.json',row)
        print(seed,row['enemy'],before['score'],'->',row['score'],flush=True)
        return row
    with ThreadPoolExecutor(2) as pool:
        rows=list(pool.map(trial,[20000000,20000003,20000008,20000011,20000001,20000004]))
    write(root/'summary.json',dict(rows=rows,old=dict(Counter(g['previous'] for g in rows)),
                                  new=dict(Counter(g['score'] for g in rows))))
    print(root,flush=True)


if __name__=='__main__':
    main()

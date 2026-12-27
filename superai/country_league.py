"""Standard Ice, Iraq learner. The second seat is on-policy only in current mirrors."""
from functools import partial

import torch
import paired8 as core

# America, France, Germany, Britain, Libya, Cuba, Russia and Yuri.
# Iraq is covered by the mirrors. Korea remains excluded.
COUNTRIES=(0,2,3,4,5,7,8,9)


def fixture(version,index):
    game=core.fixture(version,index)
    i=index%core.BATCH
    if core.mirror(game,version):
        # Most primary seats retain the standard opening. Rotate the other
        # openings through both spawns to avoid tying a script to one end.
        if (i//2+version)%2==0:
            game["style"]="standard"
    else:
        pair=(i-16)//2
        game.update(enemy_side=COUNTRIES[(pair+version-1)%len(COUNTRIES)],
                    style="standard",enemy_style="standard")
    return game


def validate_batch(rows,version,first,policy,expected):
    if len(rows)!=core.BATCH or first!=core.BATCH*version:
        raise ValueError("Incomplete country league")
    seen=set()
    for i,row in enumerate(rows,first):
        g=fixture(version,i)
        dual=core.mirror(g,version)
        if (any(row[k]!=v for k,v in g.items()) or row["verified"] is not True or
                row["policy"]!=policy or row["enemy_policy"]!=expected(g) or
                row["seat"]!=("p2" if g["swap"] else "p1") or row["score"] not in (0,.5,1)
                or dual!=("mirror" in row) or dual!=(policy==row["enemy_policy"])):
            raise ValueError("Country, model, seat or score disagrees with league")
        if dual:
            partner=row["mirror"]
            if (partner["seat"]!=("p1" if g["swap"] else "p2") or partner["score"]!=1-row["score"]
                    or partner["decisions"]!=(row["frames_played"]+127)//128):
                raise ValueError("Invalid current opponent")
            seen.add(partner["steps"])
        seen.add(row["telemetry"]["steps"])
    if len(seen)!=48:
        raise ValueError("Duplicate or missing trajectory")


def consolidate(net,guard):
    """Small auxiliary distillation step only on at-risk policy outputs.

    The reference labels are legal probability vectors, never the recorded
    clicks or payoffs. Preserve the GRU, critic and fresh PPO Adam moments.
    The independent hard divergence check still governs every proposal.
    """
    layer=net.model.out
    features=[]
    hook=layer.register_forward_pre_hook(lambda module,args:features.append(args[0].detach()))
    try:
        before=guard.check(net)
    finally:
        hook.remove()
    if len(features)!=1:
        raise ValueError("Expected a single policy readout")
    x=features[0]
    # Up to four corrections, each <= .003 in Euclidean norm per head.
    # Stop before the boundary to leave room for subsequent PPO updates.
    target=.80*torch.tensor(guard.caps,device=x.device)
    rates=[]
    for _ in range(4):
        logits=layer(x)[:,:12].reshape(-1,4,3)
        logp=core.retention.legal_logp(logits,guard.mask)
        kl=(guard.reference.exp()*(guard.reference-logp)).sum(-1)
        means=(kl*guard.active).sum(0)/guard.active.sum(0)
        excess=(means.detach()-target).clamp_min(0)
        if not (excess>1e-5).any():
            break
        dw,db=torch.autograd.grad(means.sum(),(layer.weight,layer.bias))
        with torch.no_grad():
            norms=(dw[:12].square().sum(1)+db[:12].square()).reshape(4,3).sum(1).clamp_min(1e-12)
            alpha=torch.minimum(excess/norms,.003/norms.sqrt()).repeat_interleave(3)
            layer.weight[:12].sub_(dw[:12]*alpha[:,None])
            layer.bias[:12].sub_(db[:12]*alpha)
            rates.append((alpha[::3]*norms.sqrt()).tolist())
    return dict(before=before,step_norms=rates)


class CountryLearner(core.PairedLearner):
    def ppo(self,*args,**kwargs):
        stats=super().ppo(*args,**kwargs)
        stats["consolidation"]=consolidate(self,self.guard)
        return stats


class CountryLeague(core.PairedIce):
    learner=CountryLearner

    def fit(self,net,episodes):
        net.guard=self.guard
        return super().fit(net,episodes)

    def league_plan(self,state):
        prior=state.get("country_league",{})
        start=prior.get("first_version",state["version"]+1)
        if not 1<=start<=state["version"]+1:
            raise ValueError("Invalid country league boundary")
        return dict(first_version=start,opponents=list(COUNTRIES),source=core.digest(__file__),
                    map="XMP32S8.MAP",learner=6,format="iraq-current-and-frozen-v1")

    def selfplay_opponent(self,p,folder,state,version,index):
        # Keep the exact snapshot, seed, interpreter and actor from the
        # previous stage. Establish both new seats before binding evidence.
        q,seed,swap=super().selfplay_opponent(p,folder,state,version,index)
        g=fixture(version,index)
        q["side"]=g["enemy_side"]
        for seat,style in ((p,g["style"]),(q,g["enemy_style"])):
            seat["args"]=[a for a in seat["args"] if not a.startswith("--human-")]
            seat["args"].extend(core.style_flags(style))
        pins=dict(policy=state["sha256"],enemy_policy=self.expected(state,g),
                  book=self.book_sha,actor=self.reader["sha"])
        players=[{k:seat[k] for k in ("bot","exe","side","args")} for seat in (p,q)]
        p["record_episode"]=partial(core.attach,game=g,players=players,pins=pins,dual=core.mirror(g,version))
        return q,seed,swap

    def validate_selfplay(self,state,version,first,rows):
        if version!=state["version"] or state["country_league"]!=self.league_plan(state):
            raise ValueError("Country league configuration changed")
        validate_batch(rows,version,first,state["sha256"],partial(self.expected,state))

    @staticmethod
    def teach(net,path,rows):
        return dict(core.PairedIce.teach(net,path,rows),
                    countries={str(side):sum(g["enemy_side"]==side for g in rows)
                               for side in (6,*COUNTRIES)})

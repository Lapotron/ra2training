import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

import bench_cuda_actor
import cuda_inference
import ice8
import micro_learning as micro
import rapid8
import transport_learning as raid


class Learning(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(torch.random.set_rng_state,torch.random.get_rng_state())

    def index(self,n):
        with (self.root/"cases.csv").open("w",newline="") as f:
            w=csv.writer(f)
            w.writerow(("row","frame","group","variant","scenario"))
            for i in range(n):
                w.writerow((i,i*16,i//12,i%12,"case"))

    def test_synthetic_rows_can_never_authorize_live_priority(self):
        data=np.zeros((360,63),np.float32)
        data[:,0]=np.arange(len(data))*16
        data[:,49:56]=1
        data[:,56:]=(np.arange(len(data))%2)[:,None]
        data[:,1:8]=data[:,56:]
        path=self.root/"micro.dat"
        path.write_bytes(micro.MAGIC+data.tobytes())
        self.index(len(data))
        a,b=micro.scenarios(self.root)
        self.assertFalse(set(a[:,0]//192) & set(b[:,0]//192))
        result=micro.fit(self.root,[],self.root/"student","cpu",steps=4)
        self.assertEqual(result["enabled"],[])
        self.assertEqual(result["parameters"],1799)
        self.assertTrue(np.all(np.fromfile(self.root/"student.micro.safe","<f4",offset=8)[-7:]==-1000))
        self.assertFalse(micro.qualified({"positives":0},{}))
        data[0,49]=0
        data[0,56]=1
        path.write_bytes(micro.MAGIC+data.tobytes())
        with self.assertRaises(ValueError):
            micro.records(path)
        path.write_bytes(micro.MAGIC+data.tobytes()[:-1])
        with self.assertRaises(ValueError):
            micro.records(path)

    def test_transport_split_and_export(self):
        data=np.zeros((360,34),np.float32)
        data[:,0]=np.arange(len(data))*16
        data[:,1]=np.arange(len(data))/len(data)
        data[:,-1]=np.arange(len(data))%6
        path=self.root/"transport.dat"
        path.write_bytes(b"RA2TRN01"+data.tobytes())
        self.index(len(data))
        report=raid.train(self.root,self.root/"player","cpu",steps=4)
        self.assertEqual(report["unseen"]["rows"],report["validation"]["rows"])
        self.assertEqual(report["layouts"]+report["validation_layouts"],30)
        self.assertEqual((self.root/"player.transport.bin").stat().st_size,8+1254*4)
        data[0,-1]=6
        path.write_bytes(b"RA2TRN01"+data.tobytes())
        with self.assertRaises(ValueError):
            raid.observations(path)

    def test_paired_checks_distinguish_numerical_drift_from_different_actions(self):
        row={"seed":1,"state":"a","frames":16,"score":.5,"observation_bytes":12,"replay":"b",
             "verified":"c","choice":"d","logs":{},"decisions":1}
        ep={k:np.zeros(1) for k in ("x","mask","a","logp","value")}
        left=dict(row=row,episode=ep)
        other=dict(row=row,episode=dict(ep,logp=np.array([1e-6])))
        self.assertFalse(bench_cuda_actor.compare(left,other)["mismatch"])
        other["episode"]["a"]=np.ones(1)
        self.assertEqual(bench_cuda_actor.compare(left,other)["mismatch"],["a"])

    def test_events_and_dispatch(self):
        log=self.root/"micro.csv"
        title="frame,infested,repair,isolate,finish,drone,capture,control\n"
        log.write_text(title+"16,1,0,1,0,0,0,0\n32,2,0,0,0,1,0,0\n")
        self.assertEqual(rapid8.micro_events(log,33)["infested"],3)
        with self.assertRaises(ValueError):
            rapid8.micro_events(log,32)
        fixed=rapid8.RapidIce.__new__(rapid8.RapidIce)
        fixed.costs={"0-0":2,"9-1":4}
        jobs=[(None,None,{"side":s},None,None,t) for s,t in [(0,False),(9,True),(0,False)]]
        self.assertEqual(fixed.dispatch(jobs),[1,0,2])

    @unittest.skipUnless(torch.cuda.is_available(),"requires local CUDA")
    def test_games_keep_independent_recurrent_memory(self):
        c=cuda_inference
        path=self.root/"v.bin"
        learner=ice8.IceLearner("cuda")
        learner.export(path)
        model=learner.model
        model.train()
        path2=self.root/"wrong.bin"
        path2.write_bytes(b"fake")
        with self.assertRaises(ValueError):
            c.check_weights(model,path2)
        rng=np.random.default_rng(485)
        with c.Inference(model,path,3).serve() as service:
            games=[service.attach({"args":["--model",str(path)]}) for _ in range(3)]
            self.assertEqual(len({g.name for g in games}),3)
            with self.assertRaises(RuntimeError):
                service.attach({"args":["--model",str(path)]})
            states=[None]*3
            with torch.inference_mode(),torch.backends.cudnn.flags(enabled=True,allow_tf32=False):
                for clients in ((0,1,2),(2,),(0,1),(1,0,2)):
                    expected={}
                    for i in clients:
                        game=games[i]
                        x=rng.standard_normal(c.FEATURES).astype(np.float32)
                        logits,v,h=model(torch.from_numpy(x).cuda().view(1,1,-1),states[i])
                        states[i]=h
                        expected[i]=torch.cat([h.flatten(),logits.flatten(),v.flatten()]).cpu().numpy()
                        game.data[:c.FEATURES]=x
                        c.HEADER.pack_into(game.region,0,c.MAGIC,game.seq+1,1,c.VERSION)
                    for i in clients:
                        c._signal(games[i].request)
                    for i in clients:
                        game=games[i]
                        self.assertEqual(c.win.WaitForSingleObject(game.reply,3000),0)
                        self.assertEqual(c.HEADER.unpack_from(game.region)[2],2)
                        np.testing.assert_allclose(game.data[c.FEATURES:],expected[i],rtol=.0005,atol=.002)
        self.assertTrue(model.training)
        self.assertEqual(service.stats()["counts"],[3,3,3])
        self.assertIsNone(games[0].data)
        with self.assertRaises(RuntimeError):
            service.attach({"args":["--model",str(path)]})


if __name__=="__main__":
    unittest.main()

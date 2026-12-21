"""Dataset-free analytical checks for the model and the experimental controls."""
import unittest
from itertools import product
import random

from evidence import core, metrics, train, project
from evidence.experiments import assign


def view(v="plan", value=5370, label="3"):
    refs=[dict(id=str(i),obj=str(i),kind="grid",axis="x",x=x,angle=0,spans=[],
               q="longitudinal",label=tag) for i,(x,tag) in enumerate([(0,"2"),(100,label)])]
    ds=[dict(id="d",axis="x",a=0,b=100,t=5,ticks=["s","t"],wit=[None,None],center=50,
             value=value,text=str(value),box=None,target="grid_distance")]
    return {"refs":refs,"dims":ds,"h":10,"alpha":None}


class TestCore(unittest.TestCase):
    def test_door(self):
        v=view()
        v["h"]=30
        v["alpha"]=3.6231884057971016
        v["dims"][0].update(a=1503.6,b=2000.4,center=1752,value=1800,target="clear_width")
        v["refs"]=[dict(obj=obj,kind=kind,id=str(i),axis="x",x=x,spans=[])
                   for i,(obj,kind,x) in enumerate([("j1","center",1476),("door","left_face",1503.6),
                                                   ("door","right_face",2000.4),("j2","center",2028)])]
        def predict():
            return core.predict(core.build(dict(id="b",views={"front":v})))["front"]["d"]
        p=predict()
        self.assertEqual(p["pair"],["1","2"])
        self.assertEqual(len(p["candidates"]),4)
        def centers(pred):
            return next(c["S"] for c in pred["candidates"] if c["pair"]==["0","3"])
        self.assertAlmostEqual(centers(p),.3767217661)
        v["alpha"]=None
        v["dims"][0]["target"]="unknown"
        self.assertAlmostEqual(centers(predict()),.6992595)

    def test_cross_support(self):
        b=dict(id="b",views={"plan":view(),"side":view()})
        def support():
            return core.build(b)["plan"]["d"]["candidates"][0]["H"]
        self.assertEqual(support(),1)
        for m,label in [(5300,"3"),(5370,"4"),(5370,None)]:
            b["views"]["side"]=view(value=m,label=label)
            self.assertEqual(support(),0)
        b["views"].pop("side")
        self.assertEqual(support(),0)
        b["views"]["side"]=view()
        rows=core.build(b)
        c=rows["plan"]["d"]["candidates"][0]
        c["f"]=[.72]*5
        c2=dict(c,pair=["a","b"],H=0,f=[.8]*5)
        rows["plan"]["d"]["candidates"].append(c2)
        self.assertEqual(core.predict(rows)["plan"]["d"]["pair"],["a","b"])
        self.assertAlmostEqual(core.predict(rows,eta=.5)["plan"]["d"]["score"],.86)
        c2["H"]=1
        self.assertAlmostEqual(core.predict(rows,eta=.5)["plan"]["d"]["score"],.90)

    def test_groups(self):
        b=dict(id="b",views={"plan":view(),"side":view(value=6100)})
        p=core.predict(core.build(b))
        self.assertEqual(next(metrics.observations(b,p))["status"],"conflict")
        links=metrics.edges({("plan","a"):["a"],("side","x"):["a"],
                             ("plan","b"):["b"],("side","y"):["b"]})
        self.assertEqual(len(links),2)

    def test_chain(self):
        opt=[[dict(U=.8,link=((1,'grid'),(2,'grid'))),dict(U=.86,link=((1,'grid'),(3,'grid')))],[dict(U=.9,link=((2,'grid'),(3,'grid')))]]
        for lam,score,first in [(0,1.76,[1]),(.15,1.70,[0]),(.06,1.70,[0,1])]:
            choice,s=core.decode_chain(opt,lam)
            self.assertAlmostEqual(score,s)
            self.assertEqual(choice,[first,[0]])
        for score,winner in [(.59,[None]),(.60,[0,None]),(.61,[0])]:
            self.assertEqual(core.decode_chain([[dict(U=score,link=((1,'grid'),(2,'grid')))]])[0],[winner])

    def test_bruteforce(self):
        rng=random.Random(0)
        for _ in range(50):
            rows=[[dict(U=rng.choice([.55,.6,.7,.9]),link=((rng.randrange(3),'grid'),(rng.randrange(3),'grid')))
                   for _ in range(rng.randrange(4))] for _ in range(rng.randint(1,5))]
            scores={}
            for path in product(*[[None]+list(range(len(row))) for row in rows]):
                states=[None if j is None else r[j] for r,j in zip(rows,path)]
                scores[path]=sum(c["U"] if c else .6 for c in states)-.15*sum(
                    bool(a and b and a["link"][1]!=b["link"][0]) for a,b in zip(states,states[1:]))
            wins,total=core.decode_chain(rows)
            self.assertAlmostEqual(max(scores.values()),total)
            for i,choices in enumerate(wins):
                self.assertEqual(set(choices),{p[i] for p,s in scores.items() if abs(s-total)<1e-9})

    def test_fit_split_and_assignment(self):
        parts=project.split({i:[str(i)] for i in range(500)})
        self.assertEqual(list(map(len,parts.values())),[350,75,75])
        self.assertEqual(assign([[1,2,10],[.5,5,3]]),[1,0])
        public=dict(id="b",views={"plan":view()})
        pair=(core.build(public),{"plan":{"d":{"pair":["0","1"]}}})
        model=train.fit([pair],[pair],smoke=True)
        self.assertAlmostEqual(sum(model["weights"]),1.)
        self.assertEqual(model["val_accuracy"],1.)
        self.assertEqual(model["eta"],0.)
        self.assertEqual(len(model["grid"]),100)

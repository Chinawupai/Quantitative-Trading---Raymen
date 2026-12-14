from unittest import TestCase
from unittest.mock import patch
import tempfile
import json
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from model import ROOT,design,fit_at,panel,target,trade,H,run,audit
from research import ledger

class ModelTests(TestCase):
    def test_no_lookahead(self):
        p=panel()
        i=len(p)-80
        q=p.copy()
        q.iloc[i+1:,0]*=1.35
        def predict(prices):
            _,x,y=design(prices)
            self.assertAlmostEqual(y[i-H-1,0],prices.iloc[i,0]/prices.iloc[i-H,0]-1)
            with threadpool_limits(limits=1):
                return [m.predict(x[i]) for m in fit_at(x,y,i)]
        np.testing.assert_allclose(predict(p),predict(q))

    def test_lot_fee_delay(self):
        p=pd.DataFrame({"a":[1.,2.,3.,4.]})
        h=trade(p,{0:np.array([.4]),1:np.array([0.])},0,capital=1000)
        np.testing.assert_allclose(h.资产,[1000,995,1190,1190])
        np.testing.assert_allclose(h.费用,[0,5,5,0])
        self.assertEqual(trade(p,{0:np.ones(1)},0,capital=100).费用.sum(),0)

    def test_filter(self):
        np.testing.assert_allclose(target(np.array([4,3,2,1,0]),np.array([-1,1,1,1,1])),[0,.4,.4,0,0])
    def test_ledger(self):
        data=dict(shares=100,cost=1.05,buys=[dict(time="2020-01-02",price=1,shares=100,fee=5)])
        path=ledger(data,pd.Series([1.,1.1],index=pd.date_range("2020-01-02",periods=2)))
        self.assertAlmostEqual(path.pl.iloc[-1],5)
    def test_retrain_preserves_first_prediction(self):
        p=panel()
        with tempfile.TemporaryDirectory() as tmp:
            from pathlib import Path
            root=Path(tmp)
            folder=root/"trained"/"paper"
            folder.mkdir(parents=True)
            file=folder/(str(p.index[-1].date())+".csv")
            file.write_bytes(b"first")
            with patch("model.ROOT",root),patch("model.PANEL",root/"temp.csv"),patch("model.panel",return_value=p):
                scores,_,_=run()
                self.assertEqual(file.read_bytes(),b"first")
                self.assertGreater(scores.iloc[-1,0],0)
                out=pd.read_csv(root/"trained"/"predictions.csv")
                self.assertTrue(out[out.信号日==out.信号日.max()].实际.isna().all())
                self.assertFalse(out.案例.any())

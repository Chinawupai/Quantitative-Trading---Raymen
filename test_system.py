import unittest
from unittest.mock import patch
from datetime import datetime
import pandas as pd
import numpy as np
from market import POOL,read,validate
from engine import actions,simulate
from streamlit.testing.v1 import AppTest

class TestSystem(unittest.TestCase):
    def setUp(self):
        self.p=read()
    def test_causal(self):
        p=self.p.copy()
        t,h,l=simulate(p)
        i=p.index.get_loc(h.index[0])
        p.iloc[i+1:]*=1.15
        _,other,ll=simulate(p)
        self.assertEqual(l.iloc[0].入选,ll.iloc[0].入选)
        end=pd.Timestamp(l.iloc[1,0])
        np.testing.assert_allclose(h.loc[:end],other.loc[:end],atol=1e-12)
        self.assertAlmostEqual(h.iloc[1,0],1-.001*h.iloc[1,2])
    def test_cash(self):
        p=self.p.copy()
        p[:]=1.
        t,h,l=simulate(p)
        self.assertEqual(t.目标权重.sum(),0)
        self.assertTrue((h.轮动==1).all())
        self.assertEqual(actions(t,{"510300":1}).iloc[0].差额,-1)
    def test_holdings(self):
        t,h,l=simulate(self.p)
        self.assertTrue((l.现金>=0).all())
        self.assertTrue((t.目标权重<=1/3).all())
        self.assertTrue((actions(t,t.目标权重.to_dict()).信号=="不变").all())
        with self.assertRaises(ValueError): actions(t,{"510300":.7,"510500":.4})
    def test_invalid_data(self):
        p=self.p.copy()
        p.iloc[20,1]=np.nan
        with self.assertRaises(ValueError): validate(p)
    def test_ui(self):
        p=self.p.loc[:self.p.index[self.p.index.dayofweek==0][-1]]
        day=p.index[-1].to_pydatetime().replace(hour=19)
        with patch("market.now",return_value=day) as clock,patch("market.read",return_value=p),patch("market.update"):
            a=AppTest.from_file("app.py",default_timeout=20).run()
            self.assertFalse(a.exception)
            next(b for b in a.button if b.label=="生成复核清单").click().run()
            self.assertTrue(any("请先核对" in w.value for w in a.warning))
            a.checkbox[0].check()
            a.number_input(key="510300").set_value(90.)
            a.number_input(key="510500").set_value(20.)
            next(b for b in a.button if b.label=="生成复核清单").click().run()
            self.assertTrue(len(a.error))
            a.number_input(key="510500").set_value(0.)
            next(b for b in a.button if b.label=="生成复核清单").click().run()
            self.assertFalse(a.exception)
            self.assertTrue(len(a.radio))
            clock.return_value=day+pd.Timedelta(days=2)
            a.run()
            self.assertTrue(next(b for b in a.button if b.label=="生成复核清单").disabled)
            self.assertFalse(len(a.radio))

if __name__=="__main__":
    unittest.main()

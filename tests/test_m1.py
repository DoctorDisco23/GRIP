import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from grip.commands import Gesture, pinch_ratio, scripted
from grip.reduced import run
from grip.experiment import evaluate

ROOT=Path(__file__).resolve().parents[1]
CASES={c['name']:c for c in json.loads((ROOT/'experiments.json').read_text())}

def test_config():
    r=ET.parse(ROOT/'assets/gripper.xml').getroot()
    assert r.find('.//freejoint') is not None
    assert len(r.findall('./actuator/position'))==4
    assert r.find('./option').get('gravity')=='0 0 -9.81'
    assert r.find('.//geom[@name="table"]').get('type')=='plane'

def test_script():
    assert scripted(0,.027)==(0,0)
    assert scripted(3,.027)==(.027,.13)
    assert scripted(5.5,.027)==(0,0)
    assert scripted(2,.1)[0]==.034

def test_gesture():
    g=Gesture(.1,1.)
    assert g.update(2,0,.2)==0
    q=g.update(0,1,1); assert .033<q<=.034
    assert g.update(None,1.2,.2)==q
    assert g.update(None,1.6,.4)==0
    with pytest.raises(ValueError): Gesture(1,.1)
    p=np.zeros((21,2)); assert pinch_ratio(p) is None
    p[9]=[0,1];p[8]=[.5,0]; assert pinch_ratio(p)==.5

@pytest.fixture(scope='module')
def nominal(): return run(CASES['nominal'])

def test_physical(nominal):
    assert np.isfinite(nominal).all()
    assert np.max(np.abs(nominal[:,7:9]))<=30
    assert np.min(nominal[:,10:12])>=0
    assert evaluate(nominal)['success']
    assert evaluate(nominal)['released']

def test_deterministic(nominal):
    np.testing.assert_array_equal(nominal,run(CASES['nominal']))

def test_step_sensitivity(nominal):
    fine=run(CASES['nominal'],max_step=.001)
    assert evaluate(fine)['success']
    np.testing.assert_allclose(fine[:,6],nominal[:,6],atol=.0005,rtol=0)

def test_failure():
    a=run(CASES['slippery']); assert not evaluate(a)['success']
    assert np.all(np.abs(a[:,12])<=CASES['slippery']['mu']*a[:,10]+1e-10)

def test_mujoco_engine():
    pytest.importorskip('mujoco')
    from grip.mjplant import run as mjrun
    a=mjrun(CASES['nominal']); assert np.isfinite(a).all()
    assert evaluate(a)['success'] and evaluate(a)['released']
    assert not evaluate(mjrun(CASES['slippery']))['success']
    np.testing.assert_array_equal(a,mjrun(CASES['nominal']))

"""Data-exposure control, original getter plus private CPU-only replay."""
import hashlib
from pathlib import Path
import pickle
import random
import numpy as np


def source_active(epoch,row):
    if type(epoch) is not int or type(row) is not int or not 1<=epoch<=40 or row<0:raise ValueError('Invalid native epoch/row')
    return hashlib.sha256(('SOURCE_EXPOSURE42:%d:%d'%(epoch,row)).encode()).digest()[0]<128


def partition(selected):
    assert len(selected)==88 and len({v['anchor'] for v in selected})==88
    order=sorted(range(88),key=lambda i:hashlib.sha256(('source-exposure-split-20261024:'+selected[i]['anchor']).encode('ascii')).digest())
    return sorted(order[:44]),sorted(order[44:])


def capture(torch):
    state=np.random.get_state()
    return random.getstate(),(state[0],state[1].copy(),*state[2:]),torch.get_rng_state().clone()


def restore(torch,state):
    random.setstate(state[0]);np.random.set_state(state[1]);torch.set_rng_state(state[2])


def same_state(torch,a,b):
    return a[0]==b[0] and a[1][0]==b[1][0] and np.array_equal(a[1][1],b[1][1]) and a[1][2:]==b[1][2:] and torch.equal(a[2],b[2])


def state_digest(state):
    return hashlib.sha256(pickle.dumps((state[0],state[1]),protocol=4)+state[2].numpy().tobytes()).hexdigest()


def array_sha(tensor):
    return hashlib.sha256(np.ascontiguousarray(tensor.numpy()).tobytes()).hexdigest()


def make_dataset(base,train,mapping):
    original_getitem=base.__getitem__;torch=train.torch
    class PrivateSourceDataset(base):
        def __getitem__(self,index):
            row=int(self.samples[index]);epoch=int(self.source_epoch)
            before=capture(torch);native=original_getitem(self,index);after=capture(torch)
            foreign=mapping.get(self.sat[row]);active=foreign is not None and source_active(epoch,row)
            alternate=native;replay_equal=True
            if active:
                native_path=(Path(self.data_root)/self.ground[row]).resolve();reader=train.read_img;redirected=[0]
                def redirected_read(path):
                    if Path(path).resolve()==native_path:redirected[0]+=1;return reader(foreign)
                    return reader(path)
                try:
                    train.read_img=redirected_read;restore(torch,before)
                    alternate=original_getitem(self,index);replayed=capture(torch)
                    replay_equal=same_state(torch,replayed,after)
                    assert redirected[0]==1 and replay_equal,'Private replay RNG or source-path mismatch'
                    assert all(torch.equal(native[k],alternate[k]) for k in [1,2,3]),'Private replay changed SAT/identity'
                finally:
                    train.read_img=reader;restore(torch,after)
            assert same_state(torch,capture(torch),after)
            metadata=dict(row=row,epoch=epoch,active=bool(active),foreign=foreign if active else '',native_IR_sha256=array_sha(native[0]),model_IR_sha256=array_sha(alternate[0]),native_SAT_sha256=array_sha(native[1]),native_post_rng_sha256=state_digest(after),replayed_rng_equal=bool(replay_equal),SAT_ids_unchanged=True,accelerator_RNG_used=False)
            return (*native,alternate[0],metadata)
    return PrivateSourceDataset


class NativeAdapter:
    def __init__(self,loader):self.loader=loader;self.owner=None
    @property
    def dataset(self):return self.loader.dataset
    def __len__(self):return len(self.loader)
    def __iter__(self):
        assert self.owner is not None
        self.dataset.source_epoch=self.owner.epoch
        for batch in self.loader:
            assert len(batch)==6
            self.native=batch[:4];self.alternate=batch[4];self.metadata=batch[5]
            yield self.native

"""Deterministic training smoke sampler."""
import json
from pathlib import Path

import numpy as np
from torch.utils.data import Sampler


class AuxSmokeSampler(Sampler):
    def __init__(self,dataset,index_file,shuffle=False,seed=None,**kwargs):
        report=json.loads(Path(index_file).read_text(encoding='utf-8'))
        members=getattr(dataset,'datasets',())
        if len(members)!=1:raise ValueError('Expected one training dataset')
        primary=members[0]
        if primary.split!='train' or primary.repeats!=1.0:
            raise ValueError('Smoke requires train split and repeats=1')
        primary._index_mapping=np.arange(primary.real_len(),dtype=np.int64)
        self.indices=report['smoke_indices']
        if len(dataset)!=report['train_length'] or not self.indices or min(self.indices)<0 or max(self.indices)>=len(dataset):
            raise ValueError('Stale smoke indices')
        print('AUX_SMOKE_INDEX_MAPPING=IDENTITY',flush=True)
    def __iter__(self):return iter(self.indices)
    def __len__(self):return len(self.indices)
    def set_epoch(self,epoch):pass

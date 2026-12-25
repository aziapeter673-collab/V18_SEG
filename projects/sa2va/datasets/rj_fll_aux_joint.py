"""All available MRI context, preserving the verified 70k LAP mask loader."""
from __future__ import annotations

import nibabel as nib
import numpy as np
from nibabel.orientations import io_orientation, ornt_transform
from PIL import Image

from .rj_fll_dce_balanced import RJFLLDCEBalancedSa2VADataset
from .data_utils import sa2va_collect_fn

ALL_PHASES = ('lap','preartery','pv','delay','adc','dwi(b0)',
              'dwi(b1)','ip','op','t2','eap')


def available_phase_paths(root,study_id,phases=ALL_PHASES):
    paths = []
    for phase in phases:
        path = next((p for p in (root/study_id/(phase+'.nii.gz'),
                                 root/study_id/(phase+'.nii')) if p.is_file()),None)
        if path is None:
            if phase=='eap':
                continue
            raise FileNotFoundError(root/study_id/(phase+'.nii.gz'))
        paths.append((phase,path))
    return paths


class RJFLLAuxJointDataset(RJFLLDCEBalancedSa2VADataset):
    def __init__(self,semantic_side=280,phases=ALL_PHASES,**kwargs):
        if tuple(phases)!=ALL_PHASES or int(semantic_side)<224 or int(semantic_side)%28:
            raise ValueError('Use the fixed phase order and a semantic side divisible by 28')
        kwargs['return_metadata'] = True
        super().__init__(phases=('lap','preartery','pv','delay'),**kwargs)
        self.all_phase_order = ALL_PHASES
        self.dce_phases = ALL_PHASES
        self.min_pixels_multi = self.max_pixels_multi = int(semantic_side)**2

    def _load_phase_images(self,record,reference_z,primary_image):
        reference = nib.load(str(self._phase_image_path(record['study_id'],'lap')))
        images, active, valid = [primary_image], ['lap'], [True]
        descriptions = [('lap','primary')]
        for phase,path in available_phase_paths(self.image_root,record['study_id'])[1:]:
            moving = nib.load(str(path))
            if moving.ndim!=3:
                raise ValueError(f'Expected 3D auxiliary volume: {path}')
            orient = ornt_transform(io_orientation(moving.affine),io_orientation(reference.affine))
            if not np.array_equal(orient,[[0,1],[1,1],[2,1]]):
                moving = moving.as_reoriented(orient)
            point = reference.affine @ np.asarray([(reference.shape[0]-1)/2,
                (reference.shape[1]-1)/2,float(reference_z),1.])
            voxel = np.linalg.solve(moving.affine,point)
            zfloat = float(voxel[2])
            z = int(np.clip(np.rint(zfloat),0,moving.shape[2]-1))
            ok = bool(all(-.5 <= float(c) <= size-.5 for c,size in zip(voxel[:3],moving.shape)))
            frame = np.rot90(np.asarray(moving.dataobj[:,:,z],dtype=np.float32),k=1)
            image = self._mri_slice_to_pil(frame)
            if image.size != primary_image.size:
                image = image.resize(primary_image.size,Image.Resampling.BICUBIC)
            images.append(image); active.append(phase); valid.append(ok)
            descriptions.append((phase,'nearest physical slice' if ok else
                'outside reference-centre coverage; global context only'))
        self.dce_phases = tuple(active)
        self._aux_phase_valid, self._aux_descriptions = valid, descriptions
        return images

    def _multiphase_instruction(self,language):
        order = '; '.join(f'{i+1}: {phase} ({status})'
                         for i,(phase,status) in enumerate(self._aux_descriptions))
        return (f'{len(self.dce_phases)} MRI images from the same study: {order}. '
                'Use available auxiliary images as context. Images may have motion '
                'or different coverage; their pixels are not assumed aligned. '
                'Segment only image 1, the LAP image.')

    def prepare_data(self,index):
        item = super().prepare_data(index)
        item['aux_phase_names'] = list(self.dce_phases)
        item['aux_phase_valid'] = list(self._aux_phase_valid)
        seg_id = self.tokenizer.convert_tokens_to_ids('[SEG]')
        if sum(int(t==seg_id) for t in item['input_ids']) != len(item['masks']):
            raise ValueError('SEG tokens truncated; increase RJ_FLL_MAX_LENGTH')
        return item


def aux_joint_collect_fn(instances,**kwargs):
    batch = sa2va_collect_fn(instances,**kwargs)
    batch['data']['aux_phase_names'] = [x['aux_phase_names'] for x in instances]
    batch['data']['aux_phase_valid'] = [x['aux_phase_valid'] for x in instances]
    return batch

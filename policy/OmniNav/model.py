"""Official OmniNav Action Former language navigation over decoded RGB."""
from pathlib import Path
import json,math,os,time
import numpy as np
from LivinPolicyLab.utils.navigation import navigation_result

def selected_action(prediction):
    wp=np.asarray(prediction['waypoints_right_forward_m'],dtype=float)
    headings=np.asarray(prediction['predicted_heading_radians'],dtype=float)
    arrivals=np.asarray(prediction['arrival_logits'],dtype=float)
    if wp.shape!=(5,2) or headings.shape!=(5,) or arrivals.shape!=(5,) or not np.isfinite(np.r_[wp.ravel(),headings,arrivals]).all():
        raise ValueError('Invalid native five-head OmniNav prediction')
    if np.all(arrivals>=0):return navigation_result(stop=True)
    r=float(np.linalg.norm(wp[0]));theta=float(headings[0])
    return navigation_result([[r*math.cos(theta),r*math.sin(theta),theta]])

class NativeBackend:
    def __init__(self,cfg):
        import torch
        from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
        self.source=cfg['source_path']
        torch.set_num_threads(4)
        self.model,loading=Qwen2_5_VLForConditionalGeneration.from_pretrained(
            cfg['model_path'],torch_dtype=torch.bfloat16,device_map={'':'cuda:0'},
            attn_implementation='flash_attention_2',local_files_only=True,output_loading_info=True)
        if any(loading.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):
            raise RuntimeError('Checkpoint incompatibility: '+str(loading))
        self.model.eval()
        self.processor=AutoProcessor.from_pretrained(cfg['model_path'],local_files_only=True)
        self.loading=loading
    def reset(self):
        self.state=None
        self.model.rope_deltas=None
    def infer(self,images,odometry,instruction):
        from .native import infer
        from PIL import Image
        prediction,state=infer(self,self.source,self.state,
            {k:Image.fromarray(v) for k,v in images.items()},odometry['xy'],odometry['yaw'],instruction)
        json.dumps(prediction,allow_nan=False)
        self.state=state
        return prediction

class Model:
    def __init__(self,model_cfg,*,backend=None):
        self.backend=backend if backend is not None else NativeBackend(model_cfg)
        self.seed=model_cfg.get('seed',0)
        self.log=Path(os.environ['RUN_LOG_DIR'])/'native_predictions.jsonl' if os.environ.get('RUN_LOG_DIR') else None
        self.reset()
    def reset(self):
        self.backend.reset();self.pending=None;self.instruction=None;self.stopped=False;self.step=0
    def update_obs(self,obs):
        if self.stopped:raise ValueError('STOP latched until reset')
        if self.pending is not None:raise ValueError('Unconsumed observation')
        instruction=obs.get('instruction')
        if not isinstance(instruction,str) or not instruction.strip():raise ValueError('Instruction required')
        if self.instruction is not None and instruction!=self.instruction:raise ValueError('Instruction changed without reset')
        images={}
        for name in ['left','right','front']:
            a=obs['vision'][name]['color']
            if not isinstance(a,np.ndarray) or a.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]!=3:raise ValueError('Decoded RGB required')
            images[name]=a.copy()
        odometry=obs['state']['odometry']
        xy=np.asarray(odometry['xy'],dtype=float);yaw=float(odometry['yaw'])
        if xy.shape!=(2,) or not np.isfinite(np.r_[xy,yaw]).all():raise ValueError('Finite odometry required')
        self.instruction=instruction;self.pending=(images,dict(xy=xy.tolist(),yaw=yaw),instruction)
    def get_action(self):
        if self.pending is None:raise ValueError('Fresh observation required')
        images,odom,instruction=self.pending;self.pending=None
        start=time.monotonic();p=self.backend.infer(images,odom,instruction);action=selected_action(p)
        if self.log:
            with self.log.open('a') as f:f.write(json.dumps(dict(seed=self.seed,step=self.step,instruction=instruction,
                measured_odometry=odom,inference_seconds=time.monotonic()-start,prediction=p,action=action),allow_nan=False)+'\n')
        self.step+=1;self.stopped=action['stop'];return action

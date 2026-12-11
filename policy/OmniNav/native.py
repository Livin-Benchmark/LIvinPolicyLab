"""Reuse the authors' R2R/RxR input builder with the already loaded OmniNav model.

No Habitat execution, evaluation coordinates or navigation heuristics are imported.
The only additions are WebSocket adaptation and explicit raw-output recording.
"""
import ast
import copy
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image


def load_native(model, root):
    import torch
    from scipy.spatial.transform import Rotation
    from qwen_vl_utils import process_vision_info
    source=Path(root)/'infer_r2r_rxr/agent/waypoint_agent.py'
    tree=ast.parse(source.read_text())
    namespace=dict(np=np,Image=Image,deepcopy=copy.deepcopy,os=os,time=time,torch=torch,
        R=Rotation,process_vision_info=process_vision_info,flow_match=False,
        PREDICT_SCALE=.3,MAX_HISTORY_FRAMES=20,NUM_CURRENT_IMAGE=3,
        INPUT_IMG_SIZE=(640,569),HISTORY_RESIZE_RATIO=1/4,NUM_ACTION_TRUNK=5)
    nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in ('QwenModel','Waypoint_Agent')]
    if len(nodes)!=2:raise RuntimeError('upstream language builder classes missing')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),namespace)
    qwen=namespace['QwenModel'].__new__(namespace['QwenModel'])
    qwen.model=model.model;qwen.processor=model.processor;qwen.nav_version='special_token'
    # Upstream agent initialization uses this factory, never reloads the checkpoint.
    namespace['QwenModel']=lambda unused:qwen
    agent=namespace['Waypoint_Agent']('',None,require_map=False)
    return agent


def infer(model, root, previous, images, base_xy, yaw, instruction):
    import torch
    if previous is None:
        agent=load_native(model,root)
    else:
        old=previous
        agent=copy.copy(old)
        # add_frame mutates lists; commit these only after successful inference.
        for name in ('rgb_list','pose_list','image_indices'):
            setattr(agent,name,list(getattr(old,name)))
    # generate_infer_prompt computes pose strings but its native language prompt
    # does not interpolate them. Supply the measured pose, never a target pose.
    pose=np.eye(4);c,s=np.cos(yaw),np.sin(yaw)
    pose[:3,:3]=[[c,-s,0],[s,c,0],[0,0,1]];pose[:2,3]=base_xy
    frames=[np.asarray(images[k].convert('RGB')) for k in ('left','right','front')]
    agent.add_frame(frames,pose)
    messages=agent.generate_infer_prompt(instruction)
    with torch.inference_mode():
        waypoints,arrivals,sine,cosine=agent.model.qwen_infer(messages)
    wp=waypoints.float().cpu().numpy().reshape(5,2)
    angles=torch.atan2(sine,cosine).float().cpu().numpy().reshape(5)
    logits=arrivals.float().cpu().numpy().reshape(5)
    prediction=dict(model_io_version='official-instruction-v1',raw_waypoints=(wp/.3).tolist(),
        raw_heading_sin=sine.float().cpu().numpy().reshape(5).tolist(),
        raw_heading_cos=cosine.float().cpu().numpy().reshape(5).tolist(),
        history_indices=list(agent.image_indices),input_coordinates_scaled=[],
        stop=bool(np.all(logits>=0)),distance_m=float(np.linalg.norm(wp[0])),turn_radians=float(angles[0]),
        waypoints_right_forward_m=wp.tolist(),predicted_heading_radians=angles.tolist(),arrival_logits=logits.tolist())
    return prediction,agent

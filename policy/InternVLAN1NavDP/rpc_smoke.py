"""Two synthetic RGB-D episodes through the real websocket transport."""
import asyncio
import json
import os
import numpy as np
from client_server.ws.protocol.client import PolicyEvalClient, PolicyEvalClientConfig
from LivinPolicyLab.utils.process_data import encode_image_bit


def synthetic_packet(step=0):
    y,x=np.mgrid[:384,:384]
    rgb=np.stack(((x+step*7)%256,(y+40)%256,((x+y)//2)%256),axis=-1).astype(np.uint8)
    # SYNTHETIC depth fixture in meters; never used as a deployment fallback.
    depth=(1.0+x/160+y/300).astype(np.float32)
    return {'instruction':'Go forward to the end of the hallway.', 'vision':{
        'front':{'color':encode_image_bit(rgb),'depth':depth},
        'down':{'color':encode_image_bit(rgb),'depth':depth.copy()}}}


async def run_client(url, on_result=None):
    client=PolicyEvalClient(PolicyEvalClientConfig(url=url,evaluation_id='navdp-synthetic',
        max_connect_attempts=1,request_timeout_s=180))
    try:
        await client.connect()
        for trial in ('episode-1','episode-2'):
            await client.reset(trial_id=trial)
            for step in range(2):
                response=await client.infer(synthetic_packet(step),trial_id=trial,step=step)
                result=response.payload['actions']
                assert type(result['stop']) is bool
                if not result['stop']:
                    path=np.asarray(result['trajectory'])
                    assert path.ndim==2 and path.shape[1]==3 and np.isfinite(path).all()
                print(json.dumps({'synthetic_rgbd':True,'trial':trial,'step':step,'result':result}),flush=True)
                if on_result:on_result(trial,step,result)
                if result['stop']:break
    finally:
        await client.close()


if __name__=='__main__':
    # Accept the common config CLI so eval.sh uses the same entrypoint shape.
    from setup_policy_server import parse_args_and_config
    config=parse_args_and_config()
    asyncio.run(run_client(config.get('server_url') or os.environ['POLICY_SERVER_URL']))

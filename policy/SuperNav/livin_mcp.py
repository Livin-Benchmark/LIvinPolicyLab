"""SuperNav four-view navigation tools for the Livin bridge (runs in the SuperNav environment).

Uses SuperNav's original tools with Livin local collision-geometry planning.
Scene initialization is owned by the benchmark; tool calls never reset it.
"""

import argparse
import base64
import json
import inspect
import os
from types import SimpleNamespace
import urllib.error
import urllib.request
import uuid


def build_server(bridge_port, *, skill_snapshot, skill_audit=None):
    from mcp.server.fastmcp import FastMCP, Image

    mcp = FastMCP("livin-local-geometry-navigation")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    latest_refs = {}
    connection_id = uuid.uuid4().hex
    if not skill_snapshot:
        raise ValueError('The official SuperNav Skills bundle is required')
    from .native_skills import SkillReader
    reader = SkillReader(skill_snapshot, skill_audit)

    @mcp.tool(description='Read a complete official SuperNav skill or reference asset. Only bundled skill paths are allowed.')
    def read_navigation_skill(path: str):
        return reader.read(path)

    def request_json(path, payload=None):
        req = urllib.request.Request(
            f"http://127.0.0.1:{bridge_port}{path}",
            data=None if payload is None else json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "X-Livin-Connection": connection_id},
        )
        try:
            with opener.open(req, timeout=600) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            raise ValueError(json.loads(exc.read()).get("error", "Navigation call rejected")) from None
        latest_refs.update(result.get('view_refs', {}))
        return result

    def render(result):
        images = result.pop("images", {})
        overlay = result.pop('overlay_image', None)
        overlay_png = result.pop('overlay_png', None)
        content = [json.dumps(result, ensure_ascii=False)]
        if overlay_png:
            content.extend(['overlay_image', Image(data=base64.b64decode(overlay_png), format='png')])
        if overlay:
            content.extend(['overlay_image: selected point on the source view',
                            Image(data=base64.b64decode(overlay), format='jpeg')])
        for view in ("front", "right", "back", "left"):
            if view in images:
                content.extend([view + " view", Image(data=base64.b64decode(images[view]), format="jpeg")])
        return content

    def request(path, payload=None):
        return render(request_json(path, payload))

    @mcp.tool(description="Read the instruction and current front/right/back/left RGB views. "
                          "The scene is already initialized. Call once per stage.")
    def hab_init_scene():
        reader.require(0)
        return request('/observation')


    from supernav.paths import asset_root
    recipe = json.loads((asset_root()/'configs/methods/geo-based-executor.json').read_text())
    os.environ.update(recipe['mcp']['environment'])
    os.environ.update(recipe['arms']['default']['environment'])
    from dataclasses import replace
    from supernav.methods.navigation import mcp_server as native_mcp
    from supernav.methods.navigation.tools.navigation_oracle import VisualPointNavigateTool, _visual_point_parameters_schema
    from supernav.methods.navigation.result_projection import _redact_global_task_result
    tool = VisualPointNavigateTool()
    tool.metadata = replace(tool.metadata, parameters_schema=_visual_point_parameters_schema())

    def native_visual_point(**kwargs):
        reader.require(0)
        reader.require(1)
        args = {key:value for key,value in kwargs.items() if value is not None}
        view = args.get('view')
        if view is not None:
            if view not in latest_refs:
                raise ValueError('Select a view from the latest initialized surround')
            if 'image_ref' in args and args['image_ref'] != latest_refs[view]:
                raise ValueError('image_ref does not match the latest observation for view')
            args['image_ref'] = latest_refs[view]
        else:
            view = next((name for name,ref in latest_refs.items() if ref == args.get('image_ref')), None)
            if view is None:
                raise ValueError('Select a current view or image_ref')
        context = SimpleNamespace(output_dir='', bridge=SimpleNamespace(
            call=lambda name,payload: request_json('/native_visual_point', dict(payload, view=view))))
        result = tool.execute(args, context)
        if not result.ok:
            raise ValueError(result.error)
        images = result.body.pop('images', {})
        overlay_png = result.body.pop('overlay_png', None)
        shaped, _ = native_mcp._shape_visual_point_response(result.body, args)
        shaped = _redact_global_task_result(shaped)
        if args.get('include_images', True):
            shaped.update(images=images, overlay_png=overlay_png)
        return render(shaped)

    params = native_mcp._extract_params(tool)
    native_visual_point.__signature__ = inspect.Signature(parameters=params)
    native_visual_point.__annotations__ = {p.name:p.annotation for p in params}
    mcp.add_tool(native_visual_point, name='hab_visual_point_navigate',
                 description=tool.metadata.description + ' Geometry/pathfinding use the Livin collision backend.')


    from supernav.methods.navigation.tools.navigation import TurnTool
    from supernav.methods.navigation.tools.session import CloseSessionTool
    from supernav.methods.navigation.tools.base import RoundState
    round_state = RoundState()

    def register_native(native_tool, name, route):
        def invoke(**kwargs):
            reader.require(0)
            args = {key:value for key,value in kwargs.items() if value is not None}
            ctx = SimpleNamespace(output_dir='', round_state=round_state, session_id='livin',
                bridge=SimpleNamespace(session_id='livin', call=lambda action,payload:
                    request_json(route, args if route == '/stop' else payload)))
            result = native_tool.execute(args, ctx)
            if not result.ok:
                raise ValueError(result.error)
            body = result.body
            images = body.pop('images', {})
            if route == '/stop' and args.get('outcome') in ('achieved','blocked'):
                body['terminal_claim'] = dict(outcome=args['outcome'],reason=args.get('reason',''))
            body = _redact_global_task_result(native_mcp._strip_eval_only_fields(body))
            if args.get('include_images', True):
                body['images'] = images
            return render(body)
        params = native_mcp._extract_params(native_tool)
        invoke.__signature__ = inspect.Signature(parameters=params)
        invoke.__annotations__ = {p.name:p.annotation for p in params}
        mcp.add_tool(invoke,name=name,description=native_tool.metadata.description)
    register_native(TurnTool(),'hab_turn','/native_turn')
    register_native(CloseSessionTool(),'hab_close_session','/stop')
    return mcp


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bridge-port', type=int, required=True)
    parser.add_argument('--transport', choices=('stdio', 'streamable-http'), default='stdio')
    parser.add_argument('--skill-snapshot', required=True)
    parser.add_argument('--skill-audit')
    args = parser.parse_args(argv)
    build_server(args.bridge_port, skill_snapshot=args.skill_snapshot,
                 skill_audit=args.skill_audit).run(transport=args.transport)



if __name__ == "__main__":
    main()

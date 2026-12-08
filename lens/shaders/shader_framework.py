"""Write Lens Studio .graphShader files made of parameter nodes + GLSL code nodes (one per stage).

Each shader spec: params (name, kind, default), code nodes (stage, GLSL, which main-graph port each output feeds).
Code-node inputs whose name matches a param's script name are wired to that param automatically.
python3 -I Tools/make_shader.py "Lens Project/Assets/Shaders"  (Touch Bloom; framework copied from Underwater Room)
"""
import os
import re
import sys

OUT = sys.argv[1]
SHADERS = {}


def yq(s):
    return '"' + s.replace('"', '\\"') + '"'


def param_node(key, level, dep, name, kind, default, y):
    title = name
    if kind in ("tex", "depthtex"):
        depth_map = "true" if kind == "depthtex" else "false"
        return f"""    {key}:
      DependencyIndex: {dep}
      LevelID: {level}
      NodeCount: 0
      NodeType: 1
      Ports:
        DepthMap:
          Variable: {depth_map}
        ExtraOutputs:
          Variable: false
        Group:
          String: ""
        PixelSize:
          IOType: 1
          Variable: [0.0, 0.0]
        ScriptName:
          String: {name}
        SortIndex:
          Variable: {dep}
        Texture:
          ClassType2: TEXTURE_OBJECT_2D
          IOType: 1
        TextureSize:
          IOType: 1
          Variable: [0.0, 0.0]
        Title:
          String: {title}
        Tooltip:
          String: ""
      PositionX: -520
      PositionY: {y}
      TemplateID: nodes_inputs_parameters_texture2d_object
      TemplateVersionMinor: 1
      Title1: Texture 2D Object Parameter
      Title2: {title}
"""
    if kind == "vec4":
        d = ", ".join(f"{float(v)}" for v in default)
        chan, dflt, out = 1, f"[{d}]", "[0.0, 0.0, 0.0, 0.0]"
    else:
        chan, dflt, out = 5, f"{float(default)}", "0.0"
    return f"""    {key}:
      DependencyIndex: {dep}
      LevelID: {level}
      NodeCount: 0
      NodeType: 1
      Ports:
        Channels:
          ItemIndex: {chan}
          ItemList: "xyzw : rgba : xyz : rgb : xy : x"
        Default:
          Variable: {dflt}
        EnableMax:
          Variable: false
        EnableMin:
          Variable: false
        Group:
          String: ""
        Max:
          Variable: 1.0
        Min:
          Variable: 0.0
        Output:
          IOType: 1
          Variable: {out}
        ScriptName:
          String: {name}
        SortIndex:
          Variable: {dep}
        Step:
          Variable: 0.01
        Title:
          String: {title}
        Tooltip:
          String: ""
      PositionX: -520
      PositionY: {y}
      TemplateID: nodes_inputs_parameters_float
      Title1: Float Parameter
      Title2: {title}
"""


def code_node(key, level, dep, title, stage, code, wiring, y):
    """wiring: {input_name: (levelID, portID, kind)}"""
    body = "\n".join("            " + line.replace("    ", "\t") if line.strip() else "" for line in code.strip("\n").split("\n"))
    ports = []
    for m in re.finditer(r"^\s*(input|output)_(\w+)\s+(\w+)\s*;", code, re.M):
        io, typ, name = m.groups()
        if io == "output":
            dim = {"float": "0.0", "vec2": "[0.0, 0.0]", "vec3": "[0.0, 0.0, 0.0]", "vec4": "[0.0, 0.0, 0.0, 0.0]"}[typ]
            ports.append(f"        {name}:\n          IOType: 1\n          Variable: {dim}")
            continue
        if name in wiring:
            lvl, port, kind = wiring[name]
            if typ.startswith("texture"):
                ports.append(f"        {name}:\n          ClassType2: TEXTURE_OBJECT_2D\n          Connection0:\n            NodeLevelID: {lvl}\n            PortID: {port}")
            else:
                dim = {"float": "0.0", "vec2": "[0.0, 0.0]", "vec3": "[0.0, 0.0, 0.0]", "vec4": "[0.0, 0.0, 0.0, 0.0]"}[typ]
                ports.append(f"        {name}:\n          Connection0:\n            NodeLevelID: {lvl}\n            PortID: {port}\n          Variable: {dim}")
    ports_s = "\n".join(ports)
    return f"""    {key}:
      DependencyIndex: {dep}
      LevelID: {level}
      NodeCount: 0
      NodeType: 1
      Ports:
        Code:
          ClassType1: TEXT
          String: |-
{body}
        CustomCodeNodeAsset:
          ClassType1: REFUID
          String: ""
        Description:
          ClassType1: TEXT
          String: ""
        Examples:
          ItemIndex: 0
          ItemList: "Custom : Input/Output/Global Types : Extra Functions : Procedural Execution : Lighting Loop : System Built-In Values/Functions"
        ID:
          Variable: {level}
        Locked:
          Variable: false
        Stage:
          ItemIndex: {1 if stage == 'pixel' else 0}
          ItemList: "Vertex : Pixel"
        Title:
          ClassType1: STRING
          String: {title}
        UseExternalFile:
          Variable: false
{ports_s}
        ngs_Height:
          Variable: 600
        ngs_Version:
          String: 0.1.0
      PositionX: -150
      PositionY: {y}
      TemplateID: node_util_custom
      TemplateVersionMinor: 2
      Title1: {title}
"""


def main_node(key, level, dep, links, write_depth=False, depth_mode=0):
    def port(name, default, cls_color=False):
        cls = "          ClassType1: COLOR\n" if cls_color else ""
        if name in links:
            lvl, p = links[name]
            return f"        {name}:\n{cls}          Connection0:\n            NodeLevelID: {lvl}\n            PortID: {p}\n          Variable: {default}"
        return f"        {name}:\n{cls}          Variable: {default}"
    return f"""    {key}:
      CommentSizeX: 0
      CommentSizeY: 0
      DependencyIndex: {dep}
      LevelID: {level}
      NodeCount: 0
      NodeType: 1
      Ports:
{port('Depth', '1.0')}
        DepthMode:
          ItemIndex: {depth_mode}
          ItemList: "Non-Linear - Normalized [0 to 1] : Linear - Normalized [-1 to 1] : View Space - Non-Normalized [-near to -far]"
{port('FinalColor', '[1.0, 1.0, 1.0, 1.0]', True)}
        Negative:
          Variable: false
        Targets:
          ItemIndex: 0
          ItemList: "1 : 2 : 3 : 4"
        Type:
          ItemIndex: 0
          ItemList: "3D : Post Effect : Hair : Gaussian Splatting"
{port('WorldPosition', '[0.0, 0.0, 0.0]')}
        WriteDepth:
          Variable: {'true' if write_depth else 'false'}
      PositionX: 300
      PositionY: 90
      TemplateID: nodes_main_graph
      Title1: Shader
      Title2: 3D
"""


def build(spec):
    nodes, level, dep, y = [], 1, 0, 0
    wiring = {}
    for (name, kind, default) in spec["params"]:
        key = f"Node{len(nodes)}"
        nodes.append(param_node(key, level, dep, name, kind, default, y))
        wiring[name] = (level, "Texture" if kind in ("tex", "depthtex") else "Output", kind)
        level += 1
        dep += 1
        y += 110
    # depth-map samplers: a built-in Texture 2D Sample node decodes the depth texture (e.g. to view-space cm)
    samplers = spec.get("samplers", [])
    if samplers:
        uv_level = level
        nodes.append(code_node(f"Node{len(nodes)}", level, dep, "Screen UV", "pixel",
                               "output_vec2 suv;\n\nvoid main()\n{\n    suv = system.getScreenUVCoord();\n}\n", {}, -400))
        level += 1
        dep += 1
        for smp in samplers:
            tex_level = wiring[smp["tex"]][0]
            smp_uv = uv_level
            if smp.get("uvCode"):
                # this sampler reads at its own screen position (e.g. a few pixels higher), from a small UV code node
                nodes.append(code_node(f"Node{len(nodes)}", level, dep, smp["name"] + " UV", "pixel", smp["uvCode"], wiring, -500))
                smp_uv = level
                level += 1
                dep += 1
            nodes.append(f"""    Node{len(nodes)}:
      DependencyIndex: {dep}
      LevelID: {level}
      NodeCount: 0
      NodeType: 1
      Ports:
        Color:
          ClassType1: COLOR
          IOType: 1
          Variable: [0.0, 0.0, 0.0, 0.0]
        Coords:
          ItemIndex: 2
          ItemList: "UV Coord 0 : UV Coord 1 : Custom"
        DepthSpace:
          ItemIndex: {smp.get("depthSpace", 2)}
          ItemList: "Screen [0, 1] : NDC [-1, 1] : View [0, inf) : View [0, -inf) : View [0, 1]"
        Texture:
          ClassType2: TEXTURE_OBJECT_2D
          Connection0:
            NodeLevelID: {tex_level}
            PortID: Texture
        UVCoord:
          Connection0:
            NodeLevelID: {smp_uv}
            PortID: suv
          Variable: [0.0, 0.0]
      PositionX: -330
      PositionY: -300
      TemplateID: node_function_util_sample
      TemplateVersionMajor: 2
      TemplateVersionMinor: 2
      Title1: Texture 2D Sample
""")
            wiring[smp["name"]] = (level, "Color", "vec4")
            level += 1
            dep += 1
    links = {}
    for c in spec["code"]:
        key = f"Node{len(nodes)}"
        nodes.append(code_node(key, level, dep, c["title"], c["stage"], c["glsl"], wiring, 60 + 300 * len(links)))
        for out_name, graph_port in c["feeds"].items():
            links[graph_port] = (level, out_name)
        # a vertex-stage node's other outputs can be read by a later pixel-stage node that declares an input of the same
        # name: Lens Studio interpolates them over the triangle (what the old "Interpolate" node did)
        if c["stage"] == "vertex":
            for m in re.finditer(r"^\s*output_(\w+)\s+(\w+)\s*;", c["glsl"], re.M):
                if m.group(2) not in c["feeds"]:
                    wiring[m.group(2)] = (level, m.group(2), m.group(1))
        level += 1
        dep += 1
    nodes.append(main_node(f"Node{len(nodes)}", level, dep, links, write_depth=bool(spec.get("write_depth")), depth_mode=int(spec.get("depth_mode", 0))))
    flags = "\n".join(f"  IsSubGraph{i}: true" for i in range(len(nodes)))
    return "SchemaVersion: 1\nNodes:\n  ChildNodes:\n" + "".join(nodes) + flags + """
  LevelID: 0
  NodeType: 3
  PositionX: 0
  PositionY: 0
  TemplateID: nodes_main_subgraph
  Title1: ""
SystemID: dev.snap.shaders
"""


# ------------------------------------------------------------------ shaders
NOISE = """
float wave(vec2 p, float t) {
    return sin(p.x * 0.090 + t * 1.30) * 0.50 + sin(p.y * 0.075 - t * 1.10) * 0.45
         + sin((p.x + p.y) * 0.140 + t * 1.90) * 0.25 + sin((p.x - p.y) * 0.210 - t * 2.40) * 0.12;
}
"""

def DEPTH_TAP(ox, oy):
    """Screen position of one of the four depth cells around the pixel (ox, oy = 0 or 1): the CENTRE of that cell of the
    depth map, so the value read is the cell's own, whatever filter the texture has.
    debugView 6 / 7 is a Preview-only stress test: the grid jumps by up to half a cell 12 times a second, like a phone's
    depth that arrives late while the phone moves (the main node also adds a few % of distance error)."""
    return """input_texture_2d depthTex;
input_float debugView;
output_vec2 suv;

float h21(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

void main()
{
    vec2 uv = system.getScreenUVCoord();
    vec2 sz = depthTex.textureSize();
    if (sz.x < 8.0 || sz.y < 8.0) {
        suv = uv;
    } else {
        if ((debugView > 5.5 && debugView < 7.5) || debugView > 8.5) {
            float sn = floor(fract(debugView) * 1000.0 + 0.5);
            float tq = sn > 0.5 ? sn : floor(system.getTimeElapsed() * 12.0);
            uv += (vec2(h21(vec2(tq, 1.0)), h21(vec2(tq, 7.0))) - 0.5) / sz;
        }
        suv = (floor(uv * sz - 0.5) + vec2(%s, %s) + 0.5) / sz;
    }
}
""" % (repr(float(ox)), repr(float(oy)))



"""Import the Izmir map and build the level /Game/Lustra/LustraWorld.

Runs inside the Unreal editor; "lustra.ps1 setup" and "lustra.ps1 build" start
it. Before that, "python -m lustra.world.export" has written the models, plant
positions and level.json to Saved/level. Running it again rebuilds the level.

Unreal's x is north, its y is east, and its unit is the centimetre.
"""

import array
import json
import os
import traceback

import unreal

SAVED_DIR = unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_saved_dir())
INPUT_DIR = os.path.join(SAVED_DIR, "level")
CONTENT_DIR = "/Game/Lustra"
LEVEL_PATH = f"{CONTENT_DIR}/LustraWorld"
# lustra.ps1 looks for this file, because the editor's exit code says nothing
# about whether the script succeeded.
RESULT_FILE = os.path.join(SAVED_DIR, "lustra_build_result.txt")

# Fire and smoke, in centimetres and seconds
FLAME_BRIGHTNESS = 3.0
# Beyond these distances plants aren't drawn.
PLANT_RANGE_CM = {
    "SM_LustraShrub0": 35000, "SM_LustraShrub1": 35000, "SM_LustraShrub2": 35000, "SM_LustraDryBush": 14000,
    "SM_LustraGrassTuft": 9000, "SM_LustraGrassPatch": 22000, "SM_LustraRock": 40000, "SM_LustraFallenTrunk": 25000,
}
PINE_RANGE_CM = 250000
# Share of the picture's height a plant fills when Unreal changes to a simpler version: about
# 70 m and 220 m away for a 10 m pine, 40 m and 100 m for a 2 m shrub. Left to itself, Unreal changes much closer.
PINE_SCREEN_SIZES = [1.0, 0.14, 0.045]
SHRUB_SCREEN_SIZES = [1.0, 0.05, 0.02]
GRASS_PATCH_SCREEN_SIZES = [1.0, 0.09, 0.035]

assets = unreal.EditorAssetLibrary
tools = unreal.AssetToolsHelpers.get_asset_tools()
materials = unreal.MaterialEditingLibrary
meshes_editor = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)


def struct(struct_class, **properties):
    """Many of Unreal's structs can't be filled in by their constructor."""
    made = struct_class()
    for name, value in properties.items():
        made.set_editor_property(name, value)
    return made


def replace_asset(name, asset_class, factory):
    path = f"{CONTENT_DIR}/{name}"
    if assets.does_asset_exist(path):
        assets.delete_asset(path)
    asset = tools.create_asset(name, CONTENT_DIR, asset_class, factory)
    if asset is None:
        raise RuntimeError(f"Could not create {path}")
    return asset


def import_file(path, directory):
    task = unreal.AssetImportTask()
    task.set_editor_property("filename", path)
    task.set_editor_property("destination_path", directory)
    task.set_editor_property("automated", True)
    task.set_editor_property("replace_existing", True)
    task.set_editor_property("save", True)
    task.set_editor_property("async_", False)
    tools.import_asset_tasks([task])


# --- Materials --------------------------------------------------------------

class MaterialBuilder:
    """A material made of a few pieces of shader code instead of a large node graph."""

    def __init__(self, name):
        self.material = replace_asset(f"M_Lustra{name}", unreal.Material, unreal.MaterialFactoryNew())

    def set(self, **properties):
        for name, value in properties.items():
            self.material.set_editor_property(name, value)
        return self

    def node(self, node_class, **properties):
        node = materials.create_material_expression(self.material, node_class, -800, 0)
        for name, value in properties.items():
            node.set_editor_property(name, value)
        return node

    def uv(self, index):
        return self.node(unreal.MaterialExpressionTextureCoordinate, coordinate_index=index)

    def texture(self, texture):
        kind = unreal.MaterialSamplerType.SAMPLERTYPE_COLOR
        if not texture.get_editor_property("srgb"):
            kind = unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR
        return self.node(unreal.MaterialExpressionTextureObject, texture=texture, sampler_type=kind)

    def to_camera(self, start=unreal.MaterialExpressionObjectPositionWS):
        """Vector to the camera that is looking, from the middle of the object's bounds unless told otherwise."""
        difference = self.node(unreal.MaterialExpressionSubtract)
        self.link(self.node(unreal.MaterialExpressionCameraPositionWS), difference, "A")
        self.link(self.node(start), difference, "B")
        short = self.node(unreal.MaterialExpressionTruncateLWC)
        self.link(difference, short, "")
        return short

    def axis(self, x, y, z, source="LOCAL"):
        """A direction of the model as it stands in the level, or of the camera (right, up, forward) for "VIEW"."""
        turned = self.node(
            unreal.MaterialExpressionTransform,
            transform_source_type=getattr(unreal.MaterialVectorCoordTransformSource, f"TRANSFORMSOURCE_{source}"),
            transform_type=unreal.MaterialVectorCoordTransform.TRANSFORM_WORLD,
        )
        self.link(self.node(unreal.MaterialExpressionConstant3Vector, constant=unreal.LinearColor(x, y, z, 0)), turned, "")
        return turned

    def link(self, source, target, name):
        if not materials.connect_material_expressions(source, "", target, name):
            raise RuntimeError(f"Could not connect {source.get_name()} to {target.get_name()}.{name}")

    def code(self, output, channels, code, **inputs):
        """Compute a material output (such as MP_BASE_COLOR) from the named inputs."""
        node = self.node(
            unreal.MaterialExpressionCustom, code=code,
            output_type=getattr(unreal.CustomMaterialOutputType, f"CMOT_FLOAT{channels}"),
            inputs=[struct(unreal.CustomInput, input_name=name) for name in inputs],
        )
        for name, source in inputs.items():
            self.link(source, node, name)
        if not materials.connect_material_property(node, "", getattr(unreal.MaterialProperty, output)):
            raise RuntimeError(f"Could not connect {output}")
        return self

    def finish(self, *usages):
        for usage in usages:
            materials.set_material_usage(self.material, usage)
        materials.recompile_material(self.material)
        assets.save_loaded_asset(self.material)
        return self.material


FLAT = "return Value;"
CELL = "float2 uv = (float2(fmod(Cell, {n}), floor(Cell / {n})) + UV) / {n};"


def plant_material(name, texture):
    m = MaterialBuilder(name).set(
        blend_mode=unreal.BlendMode.BLEND_MASKED, two_sided=True,
        shading_model=unreal.MaterialShadingModel.MSM_TWO_SIDED_FOLIAGE, opacity_mask_clip_value=0.4,
    )
    picture, uv = m.texture(texture), m.uv(0)
    # No two plants are quite the same colour.
    tint = "float3 c = Texture2DSample(Tex, TexSampler, UV).rgb * lerp(0.75, 1.2, R) * lerp(float3(1.08, 1.0, 0.85), 1, frac(R * 7));"
    random = m.node(unreal.MaterialExpressionPerInstanceRandom)
    m.code("MP_BASE_COLOR", 3, tint + "return c;", Tex=picture, UV=uv, R=random)
    m.code("MP_SUBSURFACE_COLOR", 3, tint + "return c * 0.45;", Tex=picture, UV=uv, R=random)
    m.code("MP_OPACITY_MASK", 1, "return Texture2DSample(Tex, TexSampler, UV).a;", Tex=picture, UV=uv)
    m.code("MP_ROUGHNESS", 1, FLAT, Value=m.node(unreal.MaterialExpressionConstant, r=0.75))
    return m.finish(unreal.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES)


def solid_material(name, texture, scale=1.0):
    m = MaterialBuilder(name)
    m.code("MP_BASE_COLOR", 3, f"return Texture2DSample(Tex, TexSampler, UV * {scale}).rgb;", Tex=m.texture(texture), UV=m.uv(0))
    m.code("MP_ROUGHNESS", 1, FLAT, Value=m.node(unreal.MaterialExpressionConstant, r=0.95))
    return m.finish(unreal.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES)


def house_material(name, texture):
    """The second UV set says how bright each face is."""
    m = MaterialBuilder(name)
    m.code("MP_BASE_COLOR", 3, "return Texture2DSample(Tex, TexSampler, UV).rgb * Tint.x;", Tex=m.texture(texture), UV=m.uv(0), Tint=m.uv(1))
    m.code("MP_ROUGHNESS", 1, FLAT, Value=m.node(unreal.MaterialExpressionConstant, r=0.85))
    return m.finish()


def ground_material(textures, half_size_m, road_edge_range_m):
    """Needle litter, dry grass and bare soil, mixed by the cover map, with the roads on top. The UVs are kilometres."""
    m = MaterialBuilder("Ground")
    near = """
float2 metres = float2(UV.x, 1 - UV.y) * 1000;
float2 map = float2(metres.x + HALF, HALF - metres.y) / (2 * HALF);
float3 w = Texture2DSample(Weights, WeightsSampler, map).rgb;
w /= max(w.r + w.g + w.b, 0.01);
// The same pictures at three sizes, each turned, so that no repeat shows from the air.
float2 fine = metres / 3.5;
float2 middle = float2(0.799 * metres.x - 0.602 * metres.y, 0.602 * metres.x + 0.799 * metres.y) / 24.5;
float2 wide = float2(0.326 * metres.x - 0.946 * metres.y, 0.946 * metres.x + 0.326 * metres.y) / 175;
float a = saturate((Depth - 1500) / 6000), b = saturate((Depth - 10000) / 30000);
// Dry grass grows in clumps, paler where it is thick, with darker ground in between: noise at four sizes.
float pixel = max(length(ddx(metres)), length(ddy(metres)));
float clumps = 0;
const float4 sizes = float4(0.55, 1.7, 6, 28), longer = float4(1, 1.6, 2, 1.5), share = float4(0.26, 0.28, 0.22, 0.24);
for (int i = 0; i < 4; i++) {
    float2 p = float2(0.94 * metres.x + 0.34 * metres.y, 0.94 * metres.y - 0.34 * metres.x) / (sizes[i] * float2(longer[i], 1));
    float2 cell = floor(p), f = smoothstep(0, 1, frac(p));
    float4 x = fmod(abs(cell.x + float4(0, 1, 0, 1)), 289), y = fmod(abs(cell.y + float4(0, 0, 1, 1)), 289);
    float4 corners = frac(sin(x * 12.9898 + y * 78.233) * 43758.5453);
    float noise = lerp(lerp(corners.x, corners.y, f.x), lerp(corners.z, corners.w, f.x), f.y);
    clumps += share[i] * lerp(noise, 0.5, saturate(pixel / (0.6 * sizes[i])));
}
// Close up the picture shows the stalks. Enlarged, its dead leaves would look giant, so use its average colour there.
float3 field = lerp(Texture2DSample(Grass, GrassSampler, fine).rgb, float3(0.446, 0.293, 0.105), a)
    * lerp(float3(0.54, 0.53, 0.56), float3(1.16, 1.05, 1.02), smoothstep(0.30, 0.70, clumps));
float3 c = w.r * LITTER + w.g * field + w.b * SOIL;
float patch = Texture2DSample(Soil, SoilSampler, metres.yx / 150).g;
c *= lerp(0.75, 1.25, saturate((patch - 0.15) * 3));
// How far inside the edge of a dirt track and of a paved road this is, in metres. Worn edges aren't straight.
float2 inside = (Texture2DSample(Roads, RoadsSampler, map).gr - 0.5) * RANGE + (patch - 0.25) * 0.8;
float track = saturate(inside.x / 0.6 + 0.5) * (1 - 0.55 * saturate((inside.x - 1.25) / 0.3));
c = lerp(c, SOIL * 1.15, track);
return lerp(c, Texture2DSample(Paved, PavedSampler, metres / 6).rgb * 0.75, saturate(inside.y / 0.25 + 0.5));
""".replace("HALF", f"{half_size_m:.1f}").replace("RANGE", f"{2 * road_edge_range_m:.1f}")
    for name in ("Litter", "Soil"):
        fine, middle, wide = (f"Texture2DSample({name}, {name}Sampler, {uv}).rgb" for uv in ("fine", "middle", "wide"))
        near = near.replace(name.upper(), f"lerp(lerp({fine}, {middle}, a), {wide}, b)")
    m.code("MP_BASE_COLOR", 3, near, UV=m.uv(0), Depth=m.node(unreal.MaterialExpressionPixelDepth), Weights=m.texture(textures["ground_weights"]),
           Litter=m.texture(textures["ground_litter"]), Grass=m.texture(textures["ground_grass"]),
           Soil=m.texture(textures["ground_soil"]), Roads=m.texture(textures["roads"]), Paved=m.texture(textures["road_paved"]))
    m.code("MP_ROUGHNESS", 1, FLAT, Value=m.node(unreal.MaterialExpressionConstant, r=1.0))
    return m.finish()


def far_ground_material(photo, far_half_size_m):
    m = MaterialBuilder("FarGround")
    m.code("MP_BASE_COLOR", 3, f"""
float2 metres = float2(UV.x, 1 - UV.y) * 1000;
float2 map = float2(metres.x + {far_half_size_m:.1f}, {far_half_size_m:.1f} - metres.y) / {2 * far_half_size_m:.1f};
return Texture2DSample(Photo, PhotoSampler, map).rgb;""", UV=m.uv(0), Photo=m.texture(photo))
    m.code("MP_ROUGHNESS", 1, FLAT, Value=m.node(unreal.MaterialExpressionConstant, r=1.0))
    return m.finish()


def flame_material(texture, frames, columns, variants, frame_px):
    """Upright pictures that turn towards the camera and play one of the loops in flame.png."""
    m = MaterialBuilder("Flame").set(
        blend_mode=unreal.BlendMode.BLEND_TRANSLUCENT, shading_model=unreal.MaterialShadingModel.MSM_UNLIT, two_sided=True)
    picture, uv, extra, time = m.texture(texture), m.uv(0), m.uv(2), m.node(unreal.MaterialExpressionTime)
    # Extra holds the start of the loop, and the variant plus a hundredth of the frames per second.
    rows = variants * frames // columns
    now = f"""
float at = frac(Time * frac(Extra.y) * 100 / {frames} + Extra.x) * {frames};
float first = floor(at), next = fmod(first + 1, {frames});
float2 cells = float2(first, next) + floor(Extra.y) * {frames};
float2 uvA = (float2(fmod(cells.x, {columns}), floor(cells.x / {columns})) + inside) / float2({columns}, {rows});
float2 uvB = (float2(fmod(cells.y, {columns}), floor(cells.y / {columns})) + inside) / float2({columns}, {rows});
float4 a = Texture2DSampleLevel(Tex, TexSampler, uvA, Level), b = Texture2DSampleLevel(Tex, TexSampler, uvB, Level);
"""
    # Neighbouring frames are far apart in the texture, so work out how much detail is needed from the picture itself.
    now = f"float2 size = float2({frame_px[0]}, {frame_px[1]});\n" \
          "float2 dx = ddx(UV) * size, dy = ddy(UV) * size;\n" \
          "float Level = clamp(0.5 * log2(max(dot(dx, dx), dot(dy, dy))), 0, 3);\n" \
          "float2 margin = 0.5 * exp2(Level) / size, inside = clamp(UV, margin, 1 - margin);" + now
    m.code("MP_EMISSIVE_COLOR", 3, now + f"return lerp(a.rgb, b.rgb, frac(at)) * {FLAME_BRIGHTNESS};",
           Tex=picture, UV=uv, Extra=extra, Time=time)
    m.code("MP_OPACITY", 1, now + "return lerp(a.a, b.a, frac(at));", Tex=picture, UV=uv, Extra=extra, Time=time)
    m.code("MP_WORLD_POSITION_OFFSET", 3, """
float3 right = normalize(cross(float3(0, 0, 1), ToCamera));
return (right - Along) * Offset.x * 100;""", ToCamera=m.to_camera(), Along=m.axis(1, 0, 0), Offset=m.uv(1))
    return m.finish()


def smoke_material(texture, life_s):
    """Puffs that rise, drift downwind (the model's Unreal y), grow and fade, over and over."""
    m = MaterialBuilder("Smoke").set(
        blend_mode=unreal.BlendMode.BLEND_TRANSLUCENT, shading_model=unreal.MaterialShadingModel.MSM_UNLIT, two_sided=True)
    picture, uv, extra, time = m.texture(texture), m.uv(0), m.uv(2), m.node(unreal.MaterialExpressionTime)
    age = f"float age = frac(Time / {life_s} + Extra.x);"
    cell = "float Cell = floor(Extra.y * 15.99);" + CELL.format(n=4)
    m.code("MP_EMISSIVE_COLOR", 3, age + cell + "return Texture2DSample(Tex, TexSampler, uv).rgb * lerp(0.55, 1.1, age);",
           Tex=picture, UV=uv, Extra=extra, Time=time)
    m.code("MP_OPACITY", 1, age + cell + """
return Texture2DSample(Tex, TexSampler, uv).a * 0.45 * smoothstep(0, 0.12, age) * (1 - smoothstep(0.55, 1, age));""",
           Tex=picture, UV=uv, Extra=extra, Time=time)
    m.code("MP_WORLD_POSITION_OFFSET", 3, age + """
float3 drift = float3(0, 0, 600 + 5500 * age) + Downwind * 6000 * pow(age, 1.3);
float3 placed = (Along * Offset.x + float3(0, 0, 1) * Offset.y) * 100;
// Face the camera from where the puff is now, or puffs near the camera show their thin edge.
float3 toward = normalize(ToCamera + placed - drift);
float3 right = normalize(cross(float3(0, 0, 1), toward + float3(0.001, 0, 0)));
float3 upward = cross(toward, right);
float size = lerp(9, 39, age);
return (right * Offset.x + upward * Offset.y) * size * 100 - placed + drift;""",
           ToCamera=m.to_camera(unreal.MaterialExpressionWorldPosition), Along=m.axis(1, 0, 0), Downwind=m.axis(0, 1, 0), Offset=m.uv(1), Extra=extra, Time=time)
    return m.finish()


def clock_material(clock):
    """Shows the time to lustra.sim.clock, in the depth image only: it knows that by its shape."""
    m = MaterialBuilder("Clock").set(shading_model=unreal.MaterialShadingModel.MSM_UNLIT, two_sided=True)
    m.code("MP_EMISSIVE_COLOR", 3, "return float3(0, 0, 0) * UV.x;", UV=m.uv(0))
    shape = clock["width_px"] / clock["height_px"]
    m.code("MP_WORLD_POSITION_OFFSET", 3, f"""
float shape = ViewSize.x / ViewSize.y;
if (abs(shape - {shape:.5f}) > 0.005) return ToCamera * 0 - Along * Corner.x - float3(0, 0, 1) * Corner.y;
uint bits = asuint(Time), cell = (uint)round(Cell.x);
bool is_near = cell == 0;
if (cell >= 1 && cell <= 32) is_near = ((bits >> (32 - cell)) & 1) != 0;
if (cell == 33) is_near = (countbits(bits) & 1) != 0;
float depth = is_near ? {clock["near_m"] * 100} : {clock["far_m"] * 100};
// Each cell covers the strip and reaches past the edge of the image.
float2 pixel = float2(lerp(-{clock["strip_px"]}, {clock["strip_px"]} - 0.5, Corner.x), (Cell.x + Corner.y) * {clock["height_px"] / clock["cells"]});
float2 slope = (pixel - float2({clock["width_px"] / 2}, {clock["height_px"] / 2})) / {clock["focal_px"]};
return ToCamera + (Forward + Right * slope.x - Up * slope.y) * depth;""",
           ViewSize=m.node(unreal.MaterialExpressionViewSize), Time=m.node(unreal.MaterialExpressionTime),
           ToCamera=m.to_camera(unreal.MaterialExpressionWorldPosition), Along=m.axis(1, 0, 0),
           Right=m.axis(1, 0, 0, "VIEW"), Up=m.axis(0, 1, 0, "VIEW"), Forward=m.axis(0, 0, 1, "VIEW"),
           Corner=m.uv(1), Cell=m.uv(2))
    return m.finish()


def scorch_blueprint():
    """A decal that blackens the ground and the plants on one block of burnt ground."""
    m = MaterialBuilder("Scorch").set(
        material_domain=unreal.MaterialDomain.MD_DEFERRED_DECAL, blend_mode=unreal.BlendMode.BLEND_TRANSLUCENT)
    m.code("MP_BASE_COLOR", 3, """
// Soot with patches of paler ash, from noise at two sizes.
float ash = 0;
for (int i = 0; i < 2; i++) {
    float2 p = At.xy / (i ? 45 : 260), cell = floor(p), f = smoothstep(0, 1, frac(p));
    float4 corners = frac(sin(float4(dot(cell, float2(12.9898, 78.233)), dot(cell + float2(1, 0), float2(12.9898, 78.233)),
        dot(cell + float2(0, 1), float2(12.9898, 78.233)), dot(cell + float2(1, 1), float2(12.9898, 78.233)))) * 43758.5453);
    ash += 0.5 * lerp(lerp(corners.x, corners.y, f.x), lerp(corners.z, corners.w, f.x), f.y);
}
return lerp(float3(0.012, 0.011, 0.010), float3(0.075, 0.072, 0.068), smoothstep(0.5, 0.95, ash));
""", At=m.node(unreal.MaterialExpressionWorldPosition))
    m.code("MP_ROUGHNESS", 1, FLAT, Value=m.node(unreal.MaterialExpressionConstant, r=1.0))
    m.code("MP_OPACITY", 1, "float2 edge = smoothstep(0, 0.12, 0.5 - abs(UV - 0.5)); return edge.x * edge.y;", UV=m.uv(0))
    material = m.finish()

    factory = unreal.BlueprintFactory()
    factory.set_editor_property("parent_class", unreal.Actor)
    blueprint = replace_asset("BP_LustraScorch", unreal.Blueprint, factory)
    subobjects = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
    root = subobjects.k2_gather_subobject_data_for_blueprint(blueprint)[0]
    handle, reason = subobjects.add_new_subobject(struct(
        unreal.AddNewSubobjectParams, parent_handle=root, new_class=unreal.DecalComponent, blueprint_context=blueprint))
    library = unreal.SubobjectDataBlueprintFunctionLibrary
    decal = library.get_object(library.get_data(handle))
    if not isinstance(decal, unreal.DecalComponent):
        raise RuntimeError(f"Could not add a decal to BP_LustraScorch: {reason}")
    decal.set_editor_property("decal_material", material)
    # 16 m blocks. The fully black middle is 76 % of these 22 m, so it covers a whole block and no lines show. Decals look along their x axis, so point that down.
    decal.set_editor_property("decal_size", unreal.Vector(3000, 1100, 1100))
    decal.set_editor_property("relative_rotation", unreal.Rotator(roll=0, pitch=-90, yaw=0))
    unreal.BlueprintEditorLibrary.compile_blueprint(blueprint)
    assets.save_loaded_asset(blueprint)
    return blueprint


def import_textures(level):
    names = sorted({t for t in level["surface_textures"].values() if t}
                   | {"ground_litter.jpg", "ground_grass.jpg", "ground_soil.jpg", "road_paved.jpg", "far_photo.jpg"})
    paths = [os.path.join(level["texture_dir"], n) for n in names] + [os.path.join(INPUT_DIR, n) for n in ("ground_weights.png", "roads.png")]
    textures = {}
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        import_file(path, f"{CONTENT_DIR}/Textures")
        texture = assets.load_asset(f"{CONTENT_DIR}/Textures/{name}")
        if not isinstance(texture, unreal.Texture2D):
            raise RuntimeError(f"Could not import {path}")
        if name in ("ground_weights", "roads"):
            texture.set_editor_property("srgb", False)
            texture.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_VECTOR_DISPLACEMENTMAP)
        if name in ("ground_weights", "roads", "far_photo"):
            texture.set_editor_property("address_x", unreal.TextureAddress.TA_CLAMP)
            texture.set_editor_property("address_y", unreal.TextureAddress.TA_CLAMP)
        if path.endswith(".png") and "plants" in path:
            # Without this, twigs and needles vanish from the smaller copies used at a distance.
            texture.set_editor_property("do_scale_mips_for_alpha_coverage", True)
            texture.set_editor_property("alpha_coverage_thresholds", unreal.Vector4(0, 0, 0, 0.4))
        if name in ("flame", "smoke"):
            # One flame uses a small part of its texture. Unreal can't tell, and would load a blurred copy.
            texture.set_editor_property("never_stream", True)
        assets.save_loaded_asset(texture)
        textures[name] = texture
    return textures


def make_materials(level, textures):
    def picture(name):
        return textures[os.path.splitext(os.path.basename(level["surface_textures"][name]))[0]]

    # Pictures with see-through parts are PNGs.
    scans = {name: plant_material if file.endswith(".png") else solid_material
             for name, file in level["surface_textures"].items() if file and file.startswith("plants/")}
    return {
        **{name: make(name, picture(name)) for name, make in scans.items()},
        **{name: house_material(name, picture(name)) for name in ("RoofTiles", "RoofMetal", "RoofConcrete", "Wall")},
        "PineBark": solid_material("PineBark", picture("PineBark")),
        "Flame": flame_material(picture("Flame"), level["flame_frames"], level["flame_columns"], level["flame_variants"], level["flame_frame_px"]),
        "Smoke": smoke_material(picture("Smoke"), level["smoke_life_s"]),
        "Clock": clock_material(level["clock"]),
        "Ground": ground_material(textures, level["half_size_m"], level["road_edge_range_m"]),
        "FarGround": far_ground_material(textures["far_photo"], level["far_half_size_m"]),
    }


# --- Models -----------------------------------------------------------------

def import_meshes(level, made_materials):
    """Import every model as /Game/Lustra/<name> and return {name: StaticMesh}."""
    meshes = {}
    for name, slots in level["models"].items():
        import_dir = f"{CONTENT_DIR}/Imported/{name}"
        if assets.does_asset_exist(f"{CONTENT_DIR}/{name}"):
            assets.delete_asset(f"{CONTENT_DIR}/{name}")
        if assets.does_directory_exist(import_dir):
            assets.delete_directory(import_dir)
        import_file(os.path.join(INPUT_DIR, f"{name}.glb"), import_dir)
        found = [
            path for path in assets.list_assets(import_dir, recursive=True)
            if isinstance(assets.load_asset(path), unreal.StaticMesh)
        ]
        if len(found) != 1:
            raise RuntimeError(f"Importing {name} gave {len(found)} static meshes, expected 1")
        # The plugin spawns objects by asset name, so the name has to be exact.
        path = f"{CONTENT_DIR}/{name}"
        if not assets.rename_asset(found[0], path):
            raise RuntimeError(f"Could not rename {found[0]} to {path}")
        assets.delete_directory(import_dir)
        mesh = assets.load_asset(path)

        nanite = mesh.get_editor_property("nanite_settings")
        nanite.set_editor_property("enabled", False)
        mesh.set_editor_property("nanite_settings", nanite)
        build = meshes_editor.get_lod_build_settings(mesh, 0)
        build.set_editor_property("recompute_normals", False)
        build.set_editor_property("generate_lightmap_u_vs", False)
        # The ground's texture coordinates are kilometres, too fine for 16 bits.
        build.set_editor_property("use_full_precision_u_vs", True)
        meshes_editor.set_lod_build_settings(mesh, 0, build)
        if len(mesh.static_materials) != len(slots):
            raise RuntimeError(f"{name} has {len(mesh.static_materials)} materials, expected {len(slots)}")
        for index, slot in enumerate(slots):
            mesh.set_material(index, made_materials[slot])
        if name.startswith(("SM_LustraSmoke", "SM_LustraFlame", "SM_LustraClock")):
            # Their materials move them, which Unreal doesn't know when it decides what is in view.
            reach = {"SM_LustraSmoke": 9000, "SM_LustraClock": 500000}.get(name, 2500)
            mesh.set_editor_property("positive_bounds_extension", unreal.Vector(reach, reach, reach))
            mesh.set_editor_property("negative_bounds_extension", unreal.Vector(reach, reach, reach if name == "SM_LustraClock" else 100))
        assets.save_loaded_asset(mesh)
        meshes[name] = mesh
    return meshes


def check_scale(level, meshes):
    """Catch a wrong unit or up axis on import before it skews every measurement."""
    height = level["pine_height_m"] * 100
    box = meshes["SM_LustraPineTall0_LOD0"].get_bounding_box()
    if not (0.85 * height < box.max.z < 1.15 * height and -150 < box.min.z < 0):
        raise RuntimeError(f"The pine imported with the wrong size: from {box.min.z:.0f} to {box.max.z:.0f} cm")
    # The tile in row 0, column 7 is the south-east corner: Unreal x (north) is low and y (east) is high.
    box = meshes["SM_LustraGround_0_7"].get_bounding_box()
    if abs(box.min.x + 204800) > 10 or abs(box.max.y - 204800) > 10:
        raise RuntimeError(f"The ground imported the wrong way round: {box}")


def join_levels_of_detail(meshes):
    """Make each plant out of its three levels of detail."""
    plants = {}
    for name in sorted(n[:-5] for n in meshes if n.endswith("_LOD0")):
        path = f"{CONTENT_DIR}/{name}"
        if assets.does_asset_exist(path):
            assets.delete_asset(path)
        plant = assets.duplicate_asset(f"{path}_LOD0", path)
        for lod in (1, 2):
            if meshes_editor.set_lod_from_static_mesh(plant, lod, meshes[f"{name}_LOD{lod}"], 0, True) < 0:
                raise RuntimeError(f"Could not add level of detail {lod} to {name}")
        unreal.log(f"Lustra: {name} would change detail at {list(meshes_editor.get_lod_screen_sizes(plant))}")
        if not meshes_editor.set_lod_screen_sizes(plant, PINE_SCREEN_SIZES if "Pine" in name else GRASS_PATCH_SCREEN_SIZES if "GrassPatch" in name else SHRUB_SCREEN_SIZES):
            raise RuntimeError(f"Could not set when {name} changes to a simpler version")
        assets.save_loaded_asset(plant)
        plants[name] = plant
    return plants


# --- Level ------------------------------------------------------------------

def scatter_plants(level, meshes):
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    for name, count in level["instances"].items():
        kind = replace_asset(f"FT_{name[3:]}", unreal.FoliageType_InstancedStaticMesh, None)
        kind.set_editor_property("mesh", meshes[name])
        reach = PLANT_RANGE_CM.get(name, PINE_RANGE_CM)
        kind.set_editor_property("cull_distance", struct(unreal.Int32Interval, min=int(reach * 0.8), max=reach))
        # Without this, burnt ground leaves its plants green.
        kind.set_editor_property("receives_decals", True)
        kind.set_editor_property("cast_shadow", name not in ("SM_LustraGrassTuft", "SM_LustraGrassPatch", "SM_LustraDryBush"))
        assets.save_loaded_asset(kind)

        values = array.array("f")
        with open(os.path.join(INPUT_DIR, f"{name}.instances"), "rb") as f:
            values.frombytes(f.read())
        if len(values) != 7 * count:
            raise RuntimeError(f"{name}.instances is incomplete")
        batch = []
        for i in range(0, len(values), 7):
            east, north, up, yaw_deg, scale_east, scale_north, scale_up = values[i:i + 7]
            batch.append(unreal.Transform(
                location=unreal.Vector(north * 100, east * 100, up * 100),
                rotation=unreal.Rotator(roll=0, pitch=0, yaw=-yaw_deg),
                scale=unreal.Vector(scale_north, scale_east, scale_up),
            ))
            if len(batch) == 20000 or i + 7 == len(values):
                unreal.InstancedFoliageActor.add_instances(world, kind, batch)
                batch = []
        unreal.log(f"Lustra: placed {count} x {name}")


def build_level(level, meshes, scorch):
    levels = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    if assets.does_asset_exist(LEVEL_PATH):
        if not levels.load_level(LEVEL_PATH):
            raise RuntimeError(f"Could not open {LEVEL_PATH}")
        actors.destroy_actors([
            a for a in actors.get_all_level_actors() if not isinstance(a, (unreal.WorldSettings, unreal.Brush))
        ])
    elif not levels.new_level(LEVEL_PATH):
        raise RuntimeError(f"Could not create {LEVEL_PATH}")

    for name, mesh in meshes.items():
        if "Ground" in name:
            actor = actors.spawn_actor_from_object(mesh, unreal.Vector(0, 0, 0))
            actor.set_actor_label(name)
            actor.set_folder_path("Ground")
    houses = actors.spawn_actor_from_object(meshes["SM_LustraHouses"], unreal.Vector(0, 0, 0))
    houses.set_actor_label("Houses")
    # The labels say that houses don't burn, so keep the soot off them.
    houses.static_mesh_component.set_editor_property("receives_decals", False)
    clock = actors.spawn_actor_from_object(meshes["SM_LustraClock"], unreal.Vector(0, 0, 0))
    clock.set_actor_label("Clock")
    clock.static_mesh_component.set_editor_property("cast_shadow", False)
    scatter_plants(level, meshes)

    def spawn(actor_class, height_cm=0, rotation=unreal.Rotator()):
        return actors.spawn_actor_from_class(actor_class, unreal.Vector(0, 0, height_cm), rotation)

    spawn(unreal.PlayerStart, 200)
    # The plugin can only spawn models that the level has already loaded.
    fire_models = [mesh for name, mesh in meshes.items() if name.startswith(("SM_LustraFlame", "SM_LustraSmoke"))]
    for asset in (*fire_models, scorch):
        actor = actors.spawn_actor_from_object(asset, unreal.Vector(0, 0, -100000))
        actor.set_actor_label(f"Loaded_{asset.get_name()}")
        actor.set_actor_hidden_in_game(True)

    sun = spawn(unreal.DirectionalLight, 1000, unreal.Rotator(roll=0, pitch=-50, yaw=30))
    sun.root_component.set_mobility(unreal.ComponentMobility.MOVABLE)
    sun.light_component.set_editor_property("atmosphere_sun_light", True)
    # Exposure is fixed (see DefaultEngine.ini); brighter sun clips the flames to white.
    sun.light_component.set_editor_property("intensity", 6.0)
    sun.light_component.set_editor_property("dynamic_shadow_distance_movable_light", 40000.0)
    spawn(unreal.SkyAtmosphere)
    sky = spawn(unreal.SkyLight, 1000)
    sky.root_component.set_mobility(unreal.ComponentMobility.MOVABLE)
    sky.light_component.set_editor_property("real_time_capture", True)
    haze = spawn(unreal.ExponentialHeightFog)
    # lustra/sim/unreal.py moves it up and down to change how far one can see.
    haze.root_component.set_mobility(unreal.ComponentMobility.MOVABLE)
    haze.component.set_editor_property("fog_density", 0.004)
    haze.component.set_editor_property("fog_height_falloff", 0.2)

    if not levels.save_current_level():
        raise RuntimeError(f"Could not save {LEVEL_PATH}")


def main():
    if os.path.exists(RESULT_FILE):
        os.remove(RESULT_FILE)
    try:
        with open(os.path.join(INPUT_DIR, "level.json"), encoding="utf-8") as f:
            level = json.load(f)
        textures = import_textures(level)
        made_materials, scorch = make_materials(level, textures), scorch_blueprint()
        meshes = import_meshes(level, made_materials)
        check_scale(level, meshes)
        meshes.update(join_levels_of_detail(meshes))
        build_level(level, meshes, scorch)
        result = "OK"
    except Exception:
        result = traceback.format_exc()
        unreal.log_error(result)
    with open(RESULT_FILE, "w", encoding="utf-8") as f:
        f.write(result)
    # The editor closes by itself after -ExecutePythonScript; quitting here too crashes it.


main()

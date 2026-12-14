"""Two scales of engagement. Blender 5.2, scene in mm on the left only.

blender --factory-startup --background --python-exit-code 1 --python images/scripts/two_scales.py -- FRESH_EXTERNAL_DIRECTORY

The ring, supports, wheel and instrument come from Grinding_contact.blend.
The enlarged cut is illustrative. No geometry or colour on the right encodes
a computed field. Typography and measurements are supplied by the parent
MyVis Nature figure at 17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880.
"""
from math import sin, cos, pi, exp
from pathlib import Path
import random
import sys
import bpy
import bmesh
from mathutils import Vector, Matrix
from bpy_extras.object_utils import world_to_camera_view

args = sys.argv[sys.argv.index("--")+1:]
out = Path(args[0]).resolve()
root = Path(__file__).resolve().parents[2]
if out.is_relative_to(root) or out.exists():
    raise ValueError("Supply a fresh rendering directory outside this project.")
out.mkdir(parents=True)
draft = "--draft" in args
bpy.ops.wm.open_mainfile(filepath=str(root/"images/blender/Grinding_contact.blend"))
s = bpy.context.scene
s.name = "Ring contact and one cutting edge"
s.render.engine = "CYCLES"
s.render.film_transparent = True
s.render.image_settings.file_format = "PNG"
s.render.image_settings.color_mode = "RGBA"
s.render.resolution_x = 2106
s.render.resolution_y = 540
s.render.resolution_percentage = 55 if draft else 100
s.cycles.samples = 4 if draft else 24
s.cycles.use_denoising = True
s.cycles.max_bounces = 7
s.cycles.transmission_bounces = 4
s.render.filepath = "//two_scales.png"
cam = s.camera
cam.data.ortho_scale = 1290
cam.location = (0, 0, 1300)
cam.rotation_euler = (0, 0, 0)


def group(name, loc, transform):
    obj = bpy.data.objects.new(name, None)
    s.collection.objects.link(obj)
    obj.empty_display_type = "PLAIN_AXES"
    obj.empty_display_size = 26
    obj.location = loc
    obj.rotation_euler = transform.to_euler()
    return obj


def r(angle, axis):
    return Matrix.Rotation(angle, 3, axis)


assembly = group("01 • Fixture and ring", (-392, -13, 0),
                 r(-.16, "X") @ r(-.50, "Y") @ r(.39, "Z"))
for obj in s.objects:
    if obj not in (assembly, cam):
        obj.parent = assembly
assert len([o for o in s.objects if o.name.startswith("Support roller")]) == 8
cut = group("02 • Enlarged engagement", (269, -53, 0), r(.072, "Z") @ r(-1.11, "X"))


def alloy(name, colour, metal=.8, rough=.25):
    m = bpy.data.materials.new(name)
    p = m.node_tree.nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value = (*colour, 1)
    p.inputs["Metallic"].default_value = metal
    p.inputs["Roughness"].default_value = rough
    return m, p


def texture(m, p, scale, strength, distance):
    tree = m.node_tree
    src = tree.nodes.new("ShaderNodeTexCoord")
    mul = tree.nodes.new("ShaderNodeVectorMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = scale
    tree.links.new(src.outputs["Object"], mul.inputs[0])
    tex = tree.nodes.new("ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value = 1
    tex.inputs["Detail"].default_value = 3
    tree.links.new(mul.outputs[0], tex.inputs["Vector"])
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = distance
    bump.inputs["Strength"].default_value = strength
    tree.links.new(tex.outputs["Fac"], bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], p.inputs["Normal"])
    return tex.outputs["Fac"]


def mesh(name, verts, faces, mat, smooth=False):
    data = bpy.data.meshes.new(name)
    data.from_pydata(verts, [], faces)
    data.update()
    obj = bpy.data.objects.new(name, data)
    s.collection.objects.link(obj)
    data.materials.append(mat)
    if smooth:
        for poly in data.polygons:
            poly.use_smooth = True
    obj.parent = cut
    return obj


def bevel(obj, amount):
    mod = obj.modifiers.new("Rounded edges", "BEVEL")
    mod.width = amount
    mod.segments = 3
    mod.limit_method = "ANGLE"
    mod.angle_limit = .18


def lamp(name, location, target, w, h, power, tint):
    area = bpy.data.lights.new(name, "AREA")
    area.shape = "RECTANGLE"
    area.size, area.size_y, area.energy, area.color = w, h, power, tint
    obj = bpy.data.objects.new(name, area)
    s.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = (Vector(target)-Vector(location)).to_track_quat("-Z", "Y").to_euler()
    obj.parent = cut


# A transverse groove retains the cutting edge's trace at positive local x.
brushed, shader = alloy("Ground steel • longitudinal texture", (.36, .45, .60), .78, .31)
texture(brushed, shader, (.012, .48, .04), .60, .44)
groove, shader = alloy("Newly exposed steel", (.73, .78, .85), .86, .185)
texture(groove, shader, (.021, .8, .05), .22, .24)
side, _ = alloy("Section edge", (.20, .26, .37), .72, .3)
nx, ny = 142, 352
verts, faces, exposed = [], [], []
for i in range(nx+1):
    x = -213 + i*565/nx
    for j in range(ny+1):
        y = -148 + j*313/ny
        extent = max(0., 1 - (min(x, 0)/25)**2)
        groove_depth = max(0., 16*extent - 16*(y/46)**2)
        lip = 3.2 * exp(-((abs(y)-46)/4.8)**2) * extent
        rough = (.24*cos(y*2.19)+.11*sin(y*1.3+x*.005)+.17*sin(y*.385))
        z = lip - groove_depth + rough*(.13 if groove_depth else 1)
        verts.append((x, y, z))
        if i and j:
            k = len(verts)-1
            faces.append((k-ny-2, k-1, k, k-ny-1))
            if groove_depth > 0:
                exposed.append(len(faces)-1)
surface = mesh("Ground face and groove", verts, faces, brushed, True)
surface.data.materials.append(groove)
for i in exposed:
    surface.data.polygons[i].material_index = 1
rim = ([i*(ny+1) for i in range(nx+1)] + [nx*(ny+1)+j for j in range(1, ny+1)]
       + [i*(ny+1)+ny for i in reversed(range(nx))] + list(reversed(range(1, ny))))
path = [verts[i] for i in rim]
n = len(path)
mesh("Section through the steel", path+[(x, y, -26) for x,y,_ in path],
     [(i, i+n, (i+1)%n+n, (i+1)%n) for i in range(n)] + [tuple(reversed(range(n,2*n)))], side)

# A slightly irregular convex hull supplies facets independently of the texture.
random.seed(621)
amber, shader = alloy("Amber abrasive", (1., .352, .019), .19, .135)
shader.inputs["IOR"].default_value = 2.04
shader.inputs["Transmission Weight"].default_value = .37
shader.inputs["Coat Weight"].default_value = .32
micro = texture(amber, shader, (.17, .17, .17), .65, 1.9)
vein = amber.node_tree.nodes.new("ShaderNodeValToRGB")
vein.color_ramp.elements[0].position = .33
vein.color_ramp.elements[0].color = (.68,.136,.004,1)
vein.color_ramp.elements[1].position = .74
vein.color_ramp.elements[1].color = (1,.53,.043,1)
amber.node_tree.links.new(micro, vein.inputs["Fac"])
amber.node_tree.links.new(vein.outputs["Color"], shader.inputs["Base Color"])
shader.inputs["Emission Color"].default_value = (1,.28,.01,1)
shader.inputs["Emission Strength"].default_value = .11
bright = amber.copy()
bright.name = "Golden crystal faces"
bright.node_tree.nodes.get(vein.name).color_ramp.elements[0].color = (.91,.31,.014,1)
bright.node_tree.nodes.get(vein.name).color_ramp.elements[1].color = (1.,.70,.19,1)
cloud = [(0, 0, -16), (-9, -14, -10), (16, 9, -15), (50, -14, -7)]
for z, cx, rx, ry, count in ((34, 23, 73, 54, 8), (84, 26, 112, 73, 11),
                              (142, 50, 98, 60, 10), (175, 93, 42, 34, 7)):
    for k in range(count):
        angle = (k + random.uniform(-.22,.22)) * 2*pi/count
        dx = rx*cos(angle)*random.uniform(.85,1.15)
        dy = ry*sin(angle)*random.uniform(.8,1.12)
        cloud.append((cx+dx, dy, z + dx*.15 + random.uniform(-12,12)))
facet = mesh("Faceted abrasive grain", cloud, [], amber)
bm = bmesh.new()
bm.from_mesh(facet.data)
res = bmesh.ops.convex_hull(bm, input=list(bm.verts))
bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
bm.to_mesh(facet.data)
bm.free()
facet.data.materials.append(bright)
for f in facet.data.polygons:
    f.material_index = int(random.random() < .32)
bevel(facet, 1.1)

# Illustrative metal ribbon in front of the cutter, opposite the trailing groove.
chip, p = alloy("Curled chip", (.73, .78, .83), .89, .24)
texture(chip, p, (.1,.9,.06), .15, .27)
strips, quads = [], []
for i in range(155):
    if i < 71:
        u = i/70
        x, z = -9 - 97*u, -12 + 94*u*u
    else:
        a = .475 + 4.4*(i-70)/84
        radius = 43 - 13*(i-70)/84
        x = -106 + radius*cos(a)-43*cos(.475)
        z = 82 + radius*sin(a)-43*sin(.475)
    width = 14-4*i/154
    for sign in [-1, 1]:
        strips.append((x + sign*width*.33*sin(.038*i),
                       -18 + sign*width - 13*i/154, z+sign*width*.35*sin(.031*i)))
    if i:
        k = len(strips)
        quads.append((k-4,k-2,k-1,k-3))
ribbon = mesh("Schematic metal chip", strips, quads, chip, True)
ribbon.modifiers.new("Chip thickness", "SOLIDIFY").thickness = 2.1
bevel(ribbon, .52)
lamp("Large diffuse panel", (-168,-115,405), (0,0,45), 300,235,840000,(1,.97,.91))
lamp("Edge reflection", (162,240,157), (40,0,53), 393,53,890000,(.85,.9,1))
lamp("Front strip", (298,-220,88), (15,0,70), 230,82,510000,(.88,.93,1))
lamp("Chip highlight", (-249,45,195), (-89,0,25), 85,127,255000,(1,.87,.66))
bpy.context.view_layer.update()
for key, obj, p in (("contact",assembly,(107,0,6)), ("sensor",assembly,(-70.6,145,-12)),
                     ("grain",cut,(41,-20,106)), ("tip",cut,(0,-12,-13)),
                     ("groove",cut,(200,0,-16))):
    v = world_to_camera_view(s,cam,obj.matrix_world @ Vector(p))
    print("ANCHOR", key, round(v.x*2106),round((1-v.y)*540))
if not draft:
    bpy.ops.wm.save_as_mainfile(filepath=str(out/"Two_scales.blend"),
                                compress=True, relative_remap=False)
s.render.filepath = str(out/"two_scales.png")
bpy.ops.render.render(write_still=True)

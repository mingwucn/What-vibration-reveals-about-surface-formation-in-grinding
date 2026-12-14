"""Illustrative contact assembly for the opening plate, Blender 5.2.

blender --factory-startup --background --python-exit-code 1 --python images/scripts/overview_scene.py -- <absolute.png>

Dimensions are mm. The 400 mm wheel and 214 mm OD are from the reported
campaign. The 6 mm wall, 15 mm width and eight support angles follow the
illustrative model in EVD-007 (P2_state_20261212T235052Z/multiscale.md).
The housing cutaway, sensor position, roller dimensions, wheel hub and bond
colour are schematic. Texture is illustrative and encodes no measured quantity.
All typography and quantitative legends belong to the parent MyVis plate,
mingwucn/MyVis@17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880.
"""
import math
from math import cos, sin, pi, radians
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector, Matrix

output = Path(sys.argv[sys.argv.index("--") + 1])
if not output.is_absolute() or output.suffix.lower() != ".png":
    raise ValueError("Expected an absolute PNG path")

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
scene.unit_settings.scale_length = 0.001
scene.render.engine = 'CYCLES'
scene.cycles.samples = 24
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 4
scene.cycles.diffuse_bounces = 1
scene.cycles.glossy_bounces = 3
scene.cycles.sample_clamp_indirect = 3
scene.cycles.seed = 31
scene.render.resolution_x = 1600
scene.render.resolution_y = 1000
scene.render.resolution_percentage = 100
scene.render.film_transparent = True
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
scene.render.image_settings.color_depth = '8'
scene.render.filepath = str(output)
scene.view_settings.view_transform = 'AgX'
scene.view_settings.look = 'AgX - Medium High Contrast'
scene.view_settings.exposure = -0.42

def ramp(tree, fac, stops):
    tag = tree.nodes.new('ShaderNodeValToRGB')
    tree.links.new(fac, tag.inputs[0])
    r = tag.color_ramp
    r.interpolation = 'EASE'
    r.elements.remove(r.elements[-1])
    for k, (value, rgb) in enumerate(stops):
        e = r.elements.new(value) if k else r.elements[0]
        e.position = value
        e.color = (*rgb, 1)
    return tag.outputs[0]

# A high-contrast strip studio is reflected by the turned surfaces.
world = bpy.data.worlds.new("Strip studio")
scene.world = world
nt = world.node_tree
back = nt.nodes.get("Background")
sky = nt.nodes.new("ShaderNodeTexCoord")
dot = nt.nodes.new("ShaderNodeVectorMath")
dot.operation = 'DOT_PRODUCT'
dot.inputs[1].default_value = (.18,-.19,.391)
nt.links.new(sky.outputs["Normal"], dot.inputs[0])
shift = nt.nodes.new("ShaderNodeMath")
shift.operation = 'ADD'
shift.inputs[1].default_value = .5
nt.links.new(dot.outputs['Value'], shift.inputs[0])
studio = ramp(nt, shift.outputs[0], [
    (0,(.35,.45,.65)),(.14,(.11,.17,.26)),(.26,(.88,1.06,1.32)),
    (.295,(.88,1.06,1.32)),(.34,(.038,.068,.097)),(.47,(.12,.18,.28)),
    (.53,(2.2,2.5,2.85)),(.56,(.72,.85,1.06)),(.63,(.06,.1,.18)),
    (.76,(.14,.23,.31)),(.84,(1.95,2.04,2.20)),(1,(.4,.55,.68))])
nt.links.new(studio, back.inputs[0])
back.inputs[1].default_value = .68

def alloy(name, rgb, metal=.8, rough=.28, grain=None):
    m = bpy.data.materials.new(name)
    t = m.node_tree
    p = t.nodes.get("Principled BSDF")
    p.inputs['Base Color'].default_value = (*rgb,1)
    p.inputs['Metallic'].default_value = metal
    p.inputs['Roughness'].default_value = rough
    if grain:
        tc = t.nodes.new("ShaderNodeTexCoord")
        n = t.nodes.new("ShaderNodeTexNoise")
        n.inputs['Scale'].default_value = 1.5 if grain == 'grit' else .8
        n.inputs['Detail'].default_value = 2.3
        n.inputs['Roughness'].default_value = .68
        t.links.new(tc.outputs['Object'], n.inputs['Vector'])
        bump = t.nodes.new("ShaderNodeBump")
        bump.inputs['Strength'].default_value = .8 if grain == 'grit' else .11
        bump.inputs['Distance'].default_value = .55 if grain == 'grit' else .025
        t.links.new(n.outputs['Fac'], bump.inputs['Height'])
        t.links.new(bump.outputs['Normal'], p.inputs['Normal'])
        if grain == 'grit':
            grit = ramp(t,n.outputs['Fac'],[(.29,(.053,.013,.002)),(.45,(.395,.106,.007)),
                                           (.54,(.91,.32,.021)),(.65,(1,.63,.21))])
            t.links.new(grit, p.inputs['Base Color'])
        elif grain == 'turned':
            wave=t.nodes.new('ShaderNodeTexWave')
            wave.wave_type='RINGS'
            wave.rings_direction='Z'
            wave.inputs['Scale'].default_value=.85
            t.links.new(tc.outputs['Object'],wave.inputs['Vector'])
            tone=ramp(t,wave.outputs[0],[(0,tuple(q*.65 for q in rgb)),(1,rgb)])
            t.links.new(tone,p.inputs['Base Color'])
    return m

steel = alloy("Bright bearing steel",(.39,.51,.7),.94,.135,'fine')
bevel = alloy("Ground bevel",(.81,.91,1),.91,.13)
turned = alloy("Turned aluminium",(.45,.59,.72),.79,.29,'turned')
web = alloy("Wheel web",(.116,.208,.337),.79,.275,'turned')
rough = alloy("CBN peripheral layer",(.97,.45,.09),.52,.42,'grit')
brass = alloy("Bond line",(.78,.342,.038),.75,.23)
dark = alloy("Gunmetal",(.043,.09,.15),.63,.34)
rail = alloy("Support frame",(.045,.105,.175),.72,.3,'fine')
black = alloy("Socket inset",(.008,.016,.029),.32,.34)
insulation = alloy("Sensor cable",(.012,.026,.043),.14,.36)
blue = alloy("Instrument blue",(.009,.153,.33),.49,.23)
nickel = alloy("Fastener",(.36,.45,.54),.85,.23)
tip = alloy("Pale metal",(.68,.78,.81),.68,.28)
ring_face = alloy("Ground face",(.46,.62,.85),.89,.195,'turned')

def pol(r, a, z=0):
    return Vector((r*cos(radians(a)), r*sin(radians(a)), z))

def shape(name, verts, faces, mat, smooth=False):
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata(verts,[],faces)
    mesh.update()
    obj=bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    mesh.materials.append(mat)
    if smooth:
        for face in mesh.polygons:
            face.use_smooth=True
    return obj

def chamfer(obj, rad):
    if rad:
        mod=obj.modifiers.new("Edge breaks",'BEVEL')
        mod.width=rad
        mod.segments=4
        mod.limit_method='ANGLE'
        mod.harden_normals=True
        normal=obj.modifiers.new("Flat faces",'WEIGHTED_NORMAL')
        normal.keep_sharp=True
    return obj

def lathe(name, at, path, mat, segments=512, start=0, sweep=360, edge=0):
    # Counterclockwise profile in the radial/axial plane.
    count=len(path)
    close=sweep==360
    points=[]
    for n in range(segments+(0 if close else 1)):
        angle=radians(start+sweep*n/segments)
        points.extend([(v[0]*cos(angle),v[0]*sin(angle),v[1]) for v in path])
    faces=[]
    for j in range(segments):
        a=j*count
        b=((j+1)%segments if close else j+1)*count
        for i in range(count):
            k=(i+1)%count
            faces.append((a+i,b+i,b+k,a+k))
    if not close:
        faces.extend([tuple(range(count)),tuple(reversed(range(segments*count,(segments+1)*count)))])
    obj=shape(name, points, faces, mat)
    obj.location=at
    mesh=obj.data
    for i,v in enumerate(path):
        if len(v)>2 and v[2] not in list(mesh.materials):
            mesh.materials.append(v[2])
    for f in mesh.polygons:
        if f.index>=segments*count:
            continue
        i=f.index%count
        a,b=path[i],path[(i+1)%count]
        if len(a)>2:
            f.material_index=list(mesh.materials).index(a[2])
        f.use_smooth=abs(a[1]-b[1])>.0001 and abs(a[0]-b[0])<.00001
    for e in mesh.edges:
        if e.vertices[0]%count == e.vertices[1]%count:
            e.use_edge_sharp=True
    return chamfer(obj,edge)

def sleeve(name,at,inside,outside,back,front,material,edge=.2,n=128):
    return lathe(name,at,[(inside,back),(outside,back),(outside,front),(inside,front)],
                 material,segments=n,edge=edge)

def bar(name,at,size,mat,angle=0,edge=.6):
    bpy.ops.mesh.primitive_cube_add(size=1,location=at)
    obj=bpy.context.object
    obj.name=name
    obj.dimensions=size
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    obj.rotation_euler.z=radians(angle)
    obj.data.materials.append(mat)
    return chamfer(obj,edge)

def pin(name,at,radius,length,mat,edge=.25,n=64,direction=(0,0,1)):
    bpy.ops.mesh.primitive_cylinder_add(vertices=n,radius=radius,depth=length,location=at)
    obj=bpy.context.object
    obj.name=name
    obj.rotation_euler=Vector(direction).to_track_quat('Z','Y').to_euler()
    obj.data.materials.append(mat)
    for face in obj.data.polygons:
        face.use_smooth=len(face.vertices)==4
    return chamfer(obj,edge)

def bolt(at,r):
    pin("Socket head",at+Vector((0,0,.15*r)),r,.32*r,nickel,.075*r)
    pin("Hex recess",at+Vector((0,0,.313*r)),.53*r,.02*r,black,.01,6)

# A relieved inner edge catches the light on the near side of the ring.
lathe("Bearing outer ring", (0,0,0), [
    (101.7,-7.5),(106.3,-7.5,bevel),(107,-6.8,steel),(107,6.8,bevel),
    (106.3,7.5,ring_face),(101.7,7.5,bevel),(101,6.8,steel),(101,3.9,bevel),
    (101.45,3.35,steel),(101.45,-3.35,bevel),(101,-3.9,steel),(101,-6.8,bevel)],
    steel,768)

W=Vector((307,0,0))
lathe("Wheel body",W,[
    (54,-9),(182,-9),(185,-13),(191.7,-13),(191.7,13,bevel),
    (190.65,14,turned),(179,14,bevel),(178.2,13.2,web),(173,8.0,web),
    (107,8,turned),(101,14,turned),(54,14)],turned,768)
lathe("Abrasive bond",W,[(191.7,-13),(193,-13),(193,13),(191.7,13)],brass,768)
lathe("Abrasive rim",W,[(193,-13),(199.5,-13),(200,-12.5),(200,12.5),
                        (199.5,13),(193,13)],rough,1024)
for radius in (109,168.5):
    sleeve("Fine turned edge",W,radius,radius+.7,7.98,8.12,nickel,.04,512)
sleeve("Retaining flange",W,48,99,13.7,22,turned,1.4,384)
sleeve("Flange relief",W,90.8,91.8,22,22.15,dark,.025,384)
sleeve("Hub",W,33,57,-19,27,nickel,1.3,384)
sleeve("Bore",W,28,34,-21,29,dark,.8,256)
pin("Spindle end",W+Vector((0,0,-6)),28,59,nickel,1.1,192)
bolt(W+Vector((0,0,23.5)),17)
for a in range(0,360,45):
    p=W+pol(75,a+15,22)
    sleeve("Seat",p,8,10,-.1,.5,dark,.14,64)
    bolt(p,7.9)

# Cut away the front of the fixture to expose the ring and rolling supports.
for name,ri,ro,z0,z1,ma,edge in [
    ("Rear carrier",104,136,-42,-18,dark,1.8),
    ("Bracket face",103,139,-24,-10,rail,1.5),
    ("Bright shoulder",135.5,137,-10,-9.55,nickel,.12),
    ("Recessed track",130.7,132.2,-10,-9.72,dark,.09)]:
    lathe(name,(0,0,0),[(ri,z0),(ro,z0),(ro,z1),(ri,z1)],ma,
          256,91,178,edge)
for a in (103,118,144,160,200,216,242,257):
    p=pol(118.5,a)
    pin("Roller pivot",p+Vector((0,0,-2.3)),7,17,nickel,.5)
    sleeve("Support roller",p,6.8,11.5,-8.6,8.6,steel,.75,96)
    sleeve("Roller bearing",p,4.8,7.4,6,8.1,dark,.28,72)
    bolt(p+Vector((0,0,7.9)),4.7)
for a in (95,131,180,229,265):
    bolt(pol(118,a,-10),4.1)

# Illustrative single triaxial sensor mounted on the stationary bracket.
a=116
bar("Mounting flat",pol(142,a,-24),(10,39,26),rail,a,1.4)
bar("Sensor foot",pol(148,a,-24),(3,32,24),tip,a,.65)
bar("Triaxial sensor",pol(161.5,a,-24),(24,29,23),blue,a,2.2)
bar("Cover",pol(161.5,a,-12.4),(19,24,1.1),blue,a,.5)
for x in (-1,1):
    for y in (-1,1):
        bolt(pol(161.5+7*x,a,-11.85)+pol(9*y,a+90),1.2)
for offset,r,depth,mat in [(175,7,5,nickel),(178,6.4,3,brass),
                           (181,6.8,4,nickel),(186,5.4,7,insulation),(191,4.2,6,black)]:
    pin("Cable fitting",pol(offset,a,-24),r,depth,mat,.45,48,pol(1,a))
wire=bpy.data.curves.new("Sensor lead",'CURVE')
wire.dimensions='3D'
wire.resolution_u=32
wire.bevel_depth=2.7
wire.bevel_resolution=6
path=wire.splines.new('BEZIER')
points=[pol(191,a,-24),pol(208,a,-24),Vector((-125,204,-20)),Vector((-185,218,-18))]
path.bezier_points.add(len(points)-1)
for h,p in zip(path.bezier_points,points):
    h.co=p
    h.handle_left_type=h.handle_right_type='AUTO'
wire.materials.append(insulation)
scene.collection.objects.link(bpy.data.objects.new("Sensor lead",wire))

def softbox(name,loc,target,w,h,power,rgb):
    light=bpy.data.lights.new(name,'AREA')
    light.shape='RECTANGLE'
    light.size=w
    light.size_y=h
    light.energy=power
    light.color=rgb
    item=bpy.data.objects.new(name,light)
    scene.collection.objects.link(item)
    item.location=loc
    item.rotation_euler=(Vector(target)-Vector(loc)).to_track_quat('-Z','Y').to_euler()

softbox("Key",(-150,15,345),(0,0,0),225,155,810000,(1,.973,.931))
softbox("Long rim",(140,280,100),(15,5,0),390,39,1220000,(.70,.85,1))
softbox("Front strip",(210,-260,140),(120,0,0),300,64,510000,(.85,.91,1))
softbox("Chase",(-45,-160,-170),(0,0,0),270,55,780000,(.59,.79,1))
softbox("Wheel reflection",(310,130,255),(185,15,0),68,310,550000,(1,.94,.87))

softbox("Steel accent",(30,-285,23),(42,-55,0),22,183,320000,(.77,.88,1))
softbox("Sensor edge",(-250,230,87),(-90,140,0),28,150,430000,(1,.89,.78))
camera=bpy.data.cameras.new("Oblique orthographic view")
camera.type='ORTHO'
camera.ortho_scale=432
camera.clip_end=3500
cam=bpy.data.objects.new("Overview",camera)
scene.collection.objects.link(cam)
scene.camera=cam
eye=Vector((-.60,-.42,math.sqrt(1-.6**2-.42**2)))
e=Vector((1,0,0))
u=(e-e.dot(eye)*eye).normalized()
v=eye.cross(u)
beta=.27
right=u*cos(beta)-v*sin(beta)
up=v*cos(beta)+u*sin(beta)
cam.rotation_euler=Matrix((right,up,eye)).transposed().to_euler()
cam.location=eye*1000+right*(160*432/1600)-up*(54*432/1600)
bpy.context.view_layer.update()
for name,p in [('centre',(0,0,0)),('ring',pol(104,48,7.5)),('ring bottom',pol(104,-77,7.5)),
               ('grit',W+pol(196,213,13)),('wheel',W+pol(155,205,8)),('contact',(107,0,7.5)),
               ('pivot',pol(118.5,200,8)),('sensor',pol(161.5,a,-12)),('arm',pol(124,180,-10))]:
    v=world_to_camera_view(scene,cam,Vector(p))
    print("PLATE",name,round(v.x*1600),round((1-v.y)*1000))
bpy.ops.render.render(write_still=True)

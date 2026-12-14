"""Blender 5.2.3. Distinct explanatory views for P2 figures 5, 18, 21 and 22.
Run in background with --python mechanics_scenes.py -- NEW_EXTERNAL_DIRECTORY.
Lengths use the illustrative section in EVD-007. The grain cutaway is a
schematic, not a snapshot of solver output. Quantitative panels use MyVis
Nature 17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880.
"""
import bpy
import json
import sys
from math import pi,sin,cos,exp
from pathlib import Path
from mathutils import Vector,Matrix
from bpy_extras.object_utils import world_to_camera_view

out=Path(sys.argv[sys.argv.index('--')+1]).resolve()
source=Path(__file__).resolve().parents[1]/'blender'/'Grinding_contact.blend'
if not out.is_absolute() or out.is_relative_to(source.parents[2]):
    raise ValueError('Choose a new directory outside the manuscript')
out.mkdir(parents=True)
views={}

def camera(s,look,eye,scale,roll=0):
    cam=s.camera
    cam.data.ortho_scale=scale
    cam.location=Vector(look)+Vector(eye).normalized()*1000
    d=(Vector(look)-cam.location).to_track_quat('-Z','Y').to_matrix()
    cam.rotation_euler=(d@Matrix.Rotation(roll,3,'Z')).to_euler()
    bpy.context.view_layer.update()

def grain():
    # Transverse section of an illustrative groove with a single faceted tip.
    def mesh(name,vertices,faces,alloy):
        m=bpy.data.meshes.new(name)
        m.from_pydata(vertices,[],faces)
        m.update()
        o=bpy.data.objects.new(name,m)
        bpy.context.scene.collection.objects.link(o)
        o.data.materials.append(bpy.data.materials[alloy])
        return o
    n=280
    verts=[]
    faces=[]
    for i in range(n+1):
        x=-113+226*i/n
        for j in range(101):
            y=-74+148*j/100
            relief=1.0*sin(.18*x+1.2)+.16*cos(x*1.7)+.11*sin(x*3.7)+3.1*exp(-((abs(x)-25)/2.3)**2)/(1+exp(.25*(y-5)))
            top=min(relief, -18+.031*x*x+.055*max(0.,y-4)**2)
            verts.append((x,y,top))
            if i and j:
                k=i*101+j
                faces.append((k-102,k-1,k,k-101))
    plate=mesh('Schematic ground surface',verts,faces,'Ground face')
    for p in plate.data.polygons:p.use_smooth=True
    edge=([i*101 for i in range(n+1)]+[101*n+i for i in range(1,101)]+
          [i*101+100 for i in reversed(range(n))]+list(reversed(range(1,100))))
    path=[verts[l] for l in edge]
    v=path+[(x,y,-36) for x,y,z in path]
    m=len(path)
    fs=[(i,i+m,(i+1)%m+m,(i+1)%m) for i in range(m)]
    fs.append(tuple(reversed(range(m,2*m))))
    mesh('Section',v,fs,'Turned aluminium')
    # A convex faceted inclusion with its lowest point at the bottom of the groove.
    verts=[(0,4,-18)]
    for j,(r,z,spin) in enumerate([(23,7,.13),(34,42,.52),(22,63,.19)]):
        for i in range(7):
            theta=2*pi*i/7+spin
            verts.append((r*cos(theta),4+r*sin(theta),z+3*sin(5*theta)))
    fs=[]
    for i in range(7):
        a,b=i+1,(i+1)%7+1
        fs.append((0,b,a))
        for k in [0,7]:
            a,b=i+1+k,(i+1)%7+1+k
            fs.extend([(a,b,b+7),(a,b+7,a+7)])
    fs.append(tuple(range(15,22)))
    facet=mesh('Illustrative cutting edge',verts,fs,'Bond line')
    b=facet.modifiers.new('Micro bevel','BEVEL')
    b.width=.65
    b.segments=3
    # Amber facet highlights and edge striations are explanatory details.
    p=facet.active_material.node_tree.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value=(1,.29,.014,1)
    p.inputs['Metallic'].default_value=.30
    p.inputs['Roughness'].default_value=.145
    p.inputs['Transmission Weight'].default_value=.38
    p.inputs['IOR'].default_value=1.95
    p.inputs['Coat Weight'].default_value=.45
    bevel=facet.active_material.copy()
    bevel.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=(1,.51,.04,1)
    facet.data.materials.append(bevel)
    for face in facet.data.polygons:
        if face.index%3==0:face.material_index=1

def guides():
    mat=bpy.data.materials['Instrument blue']
    # Illustrative coarse tessellation. The actual field is in the vector panel.
    n=80
    verts=[]
    for j in range(n):
        t=2*pi*j/n
        for r,h in [(107.18,-6.8),(107.18,6.8),(106.6,7.68),(101.4,7.68),(100.82,6.8),(100.82,-6.8)]:
            verts.append((r*cos(t),r*sin(t),h))
    faces=[]
    for j in range(n):
        for k in (0,2,4):
            a=j*6+k
            b=(j+1)%n*6+k
            faces.extend([(a,b,b+1),(a,a+1,b+1)])
    mesh=bpy.data.meshes.new("Illustrative grid")
    mesh.from_pydata(verts,[],faces)
    frame=bpy.data.objects.new('Diagram grid',mesh)
    mesh.materials.append(mat)
    bpy.context.scene.collection.objects.link(frame)
    wire=frame.modifiers.new('Thin grid','WIREFRAME')
    wire.thickness=.41
    wire.use_boundary=True
    for r1,r2,length,x in ((3,3,24,132),(7,0,14,114)):
        bpy.ops.mesh.primitive_cone_add(vertices=48,radius1=r1,radius2=r2,depth=length,location=(x,0,0),rotation=(0,-pi/2,0))
        bpy.context.object.data.materials.append(bpy.data.materials['Bond line'])

for k in ('05','18','21','22'):
    bpy.ops.wm.open_mainfile(filepath=str(source))
    s=bpy.context.scene
    s.render.resolution_x=1400
    s.render.resolution_y=1050
    s.cycles.samples=16
    anchors={}
    for o in list(s.objects):
        if o.type not in ('MESH','CURVE'):continue
        wheel=o.location.x>173
        ring=o.name=='Bearing outer ring'
        if k=='05':
            if ring:o.location.z+=136
            if wheel:o.location.x+=55
        if k=='21' or (k=='22' and (wheel or o.type=='CURVE')):
            o.hide_render=True
            o.hide_set(True)
    if k=='05':
        camera(s,(60,0,63),(-.18,-1,.42),425,0)
        anchors={'rim':(162,0,0),'ring':(0,103,143.5),'guide1':(-104,0,135),'ground1':(-104,0,6),'guide2':(0,-104,135),'ground2':(0,-104,6),'rollers':(-111,-40,8),'base':(0,-125,-12)}
    if k=='18':
        camera(s,(0,30,0),(.03,-.26,1),425,.06)
        anchors={'tip':(107,0,7.5),'sensor':(-70.8,145.2,-12),
                 'port':(-55.6,104.6,7),'ring':(0,104,7.5),'center':(0,0,0)}
    if k=='21':
        grain()
        camera(s,(0,0,6),(.68,-.82,.59),274)
        anchors={'cut':(0,-66,-18),'grain':(8,1,48),'before':(72,52,0),'edge':(0,4,0)}
    if k=='22':
        guides()
        camera(s,(-4,6,-3),(.40,-.93,.52),311,.18)
        anchors={'tool':(107,0,5),'carrier':(-122,-12,-15),'ring':(1,-104,6)}
    def projection(x):
        v=world_to_camera_view(s,s.camera,Vector(x))
        return [round(v.x,6),round(v.y,6)]
    views[k]={a:projection(x) for a,x in anchors.items()}
    if k=='18':
        views[k]['path']=[projection((104*cos(t*pi/180),104*sin(t*pi/180),8)) for t in range(0,119,2)]
    s.name='Figure '+k
    s.render.filepath='//f'+k+'.png'
    bpy.ops.wm.save_as_mainfile(filepath=str(out/f'f{k}.blend'),compress=True,relative_remap=False)
    s.render.filepath=str(out/f'f{k}.png')
    bpy.ops.render.render(write_still=True)
    (out/'anchors.json').write_text(json.dumps(views,indent=2)+'\n')

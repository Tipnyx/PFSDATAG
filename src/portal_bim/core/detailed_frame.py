"""Geometric detailing template: welded haunched portal, no structural sizing.

Axes use model XYZ (length, height, transverse). Primitive placements use IFC
XYZ (length, transverse, height), metres. Nominal axes never move with cuts.
"""
import math
from dataclasses import asdict
import numpy as np


def build_detailed_frame(p):
    if not (12 <= p.span <= 36 and 4.5 <= p.eave_height <= 12 and 1 <= p.n_bays <= 8):
        raise ValueError('Detailed template outside supported parameter range')
    if not math.isclose(p.ridge_height, p.eave_height+p.span*p.roof_slope/2, abs_tol=1e-7):
        raise ValueError('Inconsistent roof slope')
    h, e, slope = p.span/2, p.eave_height, p.roof_slope
    length = p.bay_spacing*p.n_bays
    _, dc, bc, wc, fc = p.column_section
    _, dr, br, wr, fr = p.rafter_section
    dc,bc,wc,fc,dr,br,wr,fr = [v/1000 for v in (dc,bc,wc,fc,dr,br,wr,fr)]
    _, dp,bp,lp,tp = p.purlin_section
    dp,bp,lp,tp = [v/1000 for v in (dp,bp,lp,tp)]
    parts, connections = [], []
    cos = 1/math.sqrt(1+slope*slope)
    plate_t=.012
    haunch_length=min(p.span*.10, h*.4)
    haunch_depth=dr*.8
    door_width=min(4.,p.span*.22)
    door_height=min(4.5,e-1.)
    door_depth=.20
    rules=dict(template='haunched_welded_portal_v1', axis_height_definition='rafter centreline at column axis',
               structural_design_verified=False, end_plate_thickness_m=plate_t,
               haunch_length_m=haunch_length, haunch_depth_m=haunch_depth,
               base_plate_thickness_m=.02, door_width_m=door_width, door_height_m=door_height,
               roof_purlin_max_spacing_m=1.5, secondary_seat_height_m=.05,
               omissions=['bolts and holes','weld beads','longitudinal bracing','cladding','structural load checks'])

    def part(id,role,type,section,start,end,primitives,frame=None,**extra):
        record=dict(id=id,role=role,type=type,section=section,start=start,end=end,
                    primitives=primitives,frame_index=frame,**extra)
        parts.append(record)
        return id

    def connect(a,b,kind):
        connections.append(dict(a=a,b=b,kind=kind))

    def prism(poly,origin,axis,ref,depth):
        return dict(kind='polygon',polygon=poly,origin=origin,axis=axis,ref=ref,depth=depth)

    def yz(poly,x,width):
        return prism(poly,[x-width/2,0.,0.],[1.,0.,0.],[0.,1.,0.],width)

    def box(x0,x1,y0,y1,z0,z1):
        return prism([[0.,0.],[x1-x0,0.],[x1-x0,y1-y0],[0.,y1-y0]],
                     [x0,y0,z0],[0.,0.,1.],[1.,0.,0.],z1-z0)

    def profile(kind,dims,origin,axis,ref,depth):
        return dict(kind=kind,dimensions=dims,origin=origin,axis=axis,ref=ref,depth=depth)

    # Main steel is a single fused product per column/rafter. Three plate prisms
    # form a welded I section; sloping flange thickness is measured normally.
    for frame in range(p.n_bays+1):
        x=frame*p.bay_spacing
        for sign in (-1,1):
            side='L' if sign<0 else 'R'
            zcol=sign*h
            face=sign*(h-dc/2)
            beam_end=face-sign*plate_t
            ridge_end=sign*plate_t
            tip=face-sign*haunch_length
            def top(z): return e+slope*(h-abs(z))+dr/(2*cos)
            def bottom(z):
                taper=max(0.,(abs(z)-abs(tip))/(abs(beam_end)-abs(tip)))
                return e+slope*(h-abs(z))-dr/(2*cos)-haunch_depth*taper
            coltop=top(face)
            cid=part(f'F{frame:02}_{side}_column','main_column','column',p.column_section[0],
                     [x,0.,zcol],[x,e,zcol],
                     [profile('I',[dc,bc,wc,fc],[x,zcol,0.],[0.,0.,1.],[1.,0.,0.],coltop)],frame)
            bid=part(f'F{frame:02}_{side}_base','base_plate','plate','PL20',
                     [x,-.02,zcol],[x,0.,zcol],
                     [box(x-bc/2-.08,x+bc/2+.08,zcol-dc/2-.08,zcol+dc/2+.08,-.02,0.)],frame)
            connect(cid,bid,'column_base')
            # Whole rafter, including haunch, has vertical end cuts.
            zs=sorted([beam_end,tip,ridge_end])
            web=[[z,bottom(z)] for z in zs]+[[z,top(z)] for z in reversed(zs)]
            shapes=[yz(web,x,wr)]
            shapes.append(yz([[zs[0],top(zs[0])-fr/cos],[zs[-1],top(zs[-1])-fr/cos],
                              [zs[-1],top(zs[-1])],[zs[0],top(zs[0])]],x,br))
            for za,zb in zip(zs,zs[1:]):
                ya,yb=bottom(za),bottom(zb)
                thickness=fr*math.hypot(1.,(yb-ya)/(zb-za))
                shapes.append(yz([[za,ya],[zb,yb],[zb,yb+thickness],[za,ya+thickness]],x,br))
            rid=part(f'F{frame:02}_{side}_rafter','rafter','rafter',p.rafter_section[0]+'+加腋',
                     [x,e,zcol],[x,p.ridge_height,0.],shapes,frame,
                     cut_planes_transverse_m=[beam_end,ridge_end],haunch_tip_transverse_m=tip)
            ya,yb=sorted([face,beam_end])
            pid=part(f'F{frame:02}_{side}_eaves_plate','eaves_end_plate','plate','PL12',
                     [x,bottom(beam_end),face],[x,top(beam_end),face],
                     [box(x-br/2,x+br/2,ya,yb,bottom(beam_end),top(beam_end))],frame)
            connect(cid,pid,'eaves_column_face');connect(pid,rid,'eaves_rafter_end')
            ya,yb=sorted([0.,ridge_end])
            aid=part(f'F{frame:02}_{side}_apex_plate','apex_end_plate','plate','PL12',
                     [x,bottom(ridge_end),0.],[x,top(ridge_end),0.],
                     [box(x-br/2,x+br/2,ya,yb,bottom(ridge_end),top(ridge_end))],frame)
            connect(rid,aid,'apex_rafter_end')
        connect(f'F{frame:02}_L_apex_plate',f'F{frame:02}_R_apex_plate','apex_plate_pair')

    # Separate purlin rows on either roof slope; no single C straddles the ridge.
    count=max(2,math.ceil((h-.6)/1.5)+1)
    for sign in (-1,1):
        side='L' if sign<0 else 'R'
        normal=np.array([0.,sign*slope,1.])*cos
        ref=np.array([0.,1.,-sign*slope])*cos
        for row,zabs in enumerate(np.linspace(.3,h-.3,count)):
            z=sign*float(zabs)
            roof=np.array([0.,z,e+slope*(h-zabs)+dr/(2*cos)])
            center=roof+normal*(.05+dp/2)
            for bay in range(p.n_bays):
                x0=bay*p.bay_spacing+.01;x1=(bay+1)*p.bay_spacing-.01
                mid=part(f'P_{side}_{row:02}_{bay:02}','roof_purlin','purlin',p.purlin_section[0],
                         [x0,float(center[2]),float(center[1])],[x1,float(center[2]),float(center[1])],
                         [profile('C',[dp,bp,lp,tp],[x0,float(center[1]),float(center[2])],
                                  [1.,0.,0.],ref.tolist(),x1-x0)])
                for frame in (bay,bay+1):
                    connect(mid,f'PC_{side}_{row:02}_{frame:02}','purlin_seat')
            for frame in range(p.n_bays+1):
                # A thin vertical cleat at each rafter, aligned to roof slope.
                x=frame*p.bay_spacing
                cc=roof+normal*.025
                poly=[(cc+ref*a+normal*b)[1:].tolist() for a,b in [(-.03,-.025),(.03,-.025),(.03,.025),(-.03,.025)]]
                # Seat extends longitudinally to bridge the 20 mm purlin butt gap.
                pid=part(f'PC_{side}_{row:02}_{frame:02}','purlin_cleat','plate','SEAT',
                         [x,float(roof[2]),z],[x,float(roof[2]+normal[2]*.05),float(roof[1]+normal[1]*.05)],
                         [yz(poly,x,.08)])
                connect(pid,f'F{frame:02}_{side}_rafter','rafter_seat')

    # Wall rails on the outside face, rather than through the column webs.
    heights=[float(v) for v in np.linspace(1.4,e-.6,max(2,math.ceil((e-.6)/1.6)))]
    for sign in (-1,1):
        side='L' if sign<0 else 'R'
        trans=sign*(h+dc/2+bp/2+.04)
        for row,height in enumerate(heights):
            for bay in range(p.n_bays):
                x0=bay*p.bay_spacing+.01;x1=(bay+1)*p.bay_spacing-.01
                mid=part(f'W_{side}_{row:02}_{bay:02}','wall_girt','purlin',p.purlin_section[0],
                         [x0,height,trans],[x1,height,trans],
                         [profile('C',[dp,bp,lp,tp],[x0,trans,height],[1.,0.,0.],[0.,1.,0.],x1-x0)])
                for frame in (bay,bay+1): connect(mid,f'WC_{side}_{row:02}_{frame:02}','wall_rail_seat')
            for frame in range(p.n_bays+1):
                x=frame*p.bay_spacing
                y0,y1=sorted([sign*(h+dc/2),trans-sign*bp/2])
                pid=part(f'WC_{side}_{row:02}_{frame:02}','wall_cleat','plate','PL8',
                         [x,height,y0],[x,height,y1],[box(x-.04,x+.04,y0,y1,height-.004,height+.004)])
                connect(pid,f'F{frame:02}_{side}_column','column_wall_seat')

    # End-wall posts support rails at intervals; door jambs are independent RHS.
    for frame in (0,p.n_bays):
        x=frame*p.bay_spacing
        outward=-1 if frame==0 else 1
        gx=x+outward*(max(bc,br)/2+.04+door_depth/2)
        # Gable posts reach the underside of the local roof member. Door lintel
        # height remains independent; these are continuous posts, not split bars.
        post_z=sorted(set([-h,h,-door_width/2,door_width/2]+[float(v) for v in np.linspace(-h,h,math.ceil(p.span/5)+1)
                                                        if abs(v)>door_width/2+.3]))
        for index,z in enumerate(post_z):
            jamb=math.isclose(abs(z),door_width/2)
            def underside(zz):
                if abs(zz)>=h-dc/2:
                    return e+slope*dc/2+dr/(2*cos)
                end=h-dc/2-plate_t
                tip=h-dc/2-haunch_length
                taper=max(0.,(abs(zz)-tip)/(end-tip))
                return e+slope*(h-abs(zz))-dr/(2*cos)-haunch_depth*taper
            post_top=min(underside(z-.1),underside(z+.1))-.012
            mid=part(f'G{frame:02}_post_{index:02}','door_jamb' if jamb else 'gable_post','column','RHS200x200x6',
                     [gx,0.,z],[gx,post_top,z],[profile('RHS',[.2,.2,.006],[gx,z,0.],[0.,0.,1.],[1.,0.,0.],post_top)])
            base=part(mid+'_base','base_plate','plate','PL20',[gx,-.02,z],[gx,0.,z],
                      [box(gx-.18,gx+.18,z-.18,z+.18,-.02,0.)])
            connect(mid,base,'gable_base')
            # Simplified top tie plate bridges the longitudinal installation
            # offset; sloped upper edge meets the selected main member.
            side='L' if z<0 else 'R'
            xa=x+outward*(bc/2-.02 if abs(z)>=h-dc/2 else br/2-.02)
            xb=gx+outward*.08
            za,zb=z-.08,z+.08
            poly=[[za,post_top],[zb,post_top],[zb,underside(zb)+.008],[za,underside(za)+.008]]
            tie=part(mid+'_tie','gable_top_tie','plate','PLATE',
                     [xa,post_top,z],[xb,post_top,z],[yz(poly,(xa+xb)/2,abs(xb-xa))])
            connect(mid,tie,'gable_post_top')
            connect(tie,f'F{frame:02}_{side}_'+('column' if abs(z)>=h-dc/2 else 'rafter'),'gable_roof_tie')
        # Header ends at the inner jamb faces. Door width is axis-to-axis;
        # clear opening is explicitly reported separately.
        part(f'G{frame:02}_header','door_header','rafter','RHS200x100x5',
             [gx,door_height,-door_width/2+.1],[gx,door_height,door_width/2-.1],
             [profile('RHS',[.2,.1,.005],[gx,-door_width/2+.1,door_height],
                      [0.,1.,0.],[1.,0.,0.],door_width-.2)])
        for z in (-door_width/2,door_width/2):
            idx=post_z.index(z)
            connect(f'G{frame:02}_header',f'G{frame:02}_post_{idx:02}','door_header_face')
        # Rectangular hollow rails are set between post faces, with a positive
        # clearance from the opening. This avoids the old full-span floating rails.
        for row,height in enumerate(heights):
            for index,(za,zb) in enumerate(zip(post_z,post_z[1:])):
                if za>=-door_width/2-1e-8 and zb<=door_width/2+1e-8 and height-.06<door_height+.1:
                    continue
                mid=part(f'G{frame:02}_rail_{row:02}_{index:02}','gable_girt','purlin','RHS120x80x4',
                         [gx,height,za+.1],[gx,height,zb-.1],
                         [profile('RHS',[.12,.08,.004],[gx,za+.1,height],
                                  [0.,1.,0.],[1.,0.,0.],zb-za-.2)])
                connect(mid,f'G{frame:02}_post_{index:02}','gable_rail_face')
                connect(mid,f'G{frame:02}_post_{index+1:02}','gable_rail_face')
    rules['door_clear_width_m']=door_width-.2
    rules['door_clear_height_m']=door_height-.1
    rules['roof_rows_per_slope']=count
    params=asdict(p)
    for key in ('column_section','rafter_section','purlin_section'): params[key]=params[key][0]
    source_params=dict(params)
    params['n_purlins_per_slope']=count
    return dict(schema_version='2.0',structure_mode='detailed',params=params,source_params=source_params,detail_rules=rules,
                members=parts,connections=connections)


def write_detailed_ifc(sample,path):
    import ifcopenshell
    from ifcopenshell.api import run
    from ifcopenshell.api.root import create_entity
    from ifcopenshell.api.pset import add_pset,edit_pset
    from ifcopenshell.api.material import add_material,assign_material
    from ifcopenshell.api.type import assign_type
    from portal_bim.core.ifc_writer import _assign_units
    model=run('project.create_file',version='IFC4')
    project=create_entity(model,ifc_class='IfcProject',name='Detailed portal frame')
    parent=project
    for cls,name in [('IfcSite','Site'),('IfcBuilding','Portal frame'),('IfcBuildingStorey','Ground')]:
        node=create_entity(model,ifc_class=cls,name=name)
        run('aggregate.assign_object',model,products=[node],relating_object=parent)
        parent=node
    _assign_units(model)
    context=run('context.add_context',model,context_type='Model')
    body=run('context.add_context',model,context_type='Model',context_identifier='Body',target_view='MODEL_VIEW',parent=context)

    def direction(v): return model.create_entity('IfcDirection',DirectionRatios=tuple(float(x) for x in v))
    def position(p):
        return model.create_entity('IfcAxis2Placement3D',
                Location=model.create_entity('IfcCartesianPoint',Coordinates=tuple(float(x) for x in p['origin'])),
                Axis=direction(p['axis']),RefDirection=direction(p['ref']))
    def solid(p):
        kind=p['kind']
        if kind=='polygon':
            points=[model.create_entity('IfcCartesianPoint',Coordinates=tuple(float(x) for x in v)) for v in p['polygon']+[p['polygon'][0]]]
            profile=model.create_entity('IfcArbitraryClosedProfileDef',ProfileType='AREA',OuterCurve=model.create_entity('IfcPolyline',Points=points))
        elif kind=='I':
            d,b,w,f=p['dimensions']
            profile=model.create_entity('IfcIShapeProfileDef',ProfileType='AREA',OverallDepth=d,OverallWidth=b,WebThickness=w,FlangeThickness=f)
        elif kind=='C':
            d,b,l,t=p['dimensions']
            profile=model.create_entity('IfcCShapeProfileDef',ProfileType='AREA',Depth=d,Width=b,Girth=l,WallThickness=t)
        elif kind=='RHS':
            d,b,t=p['dimensions']
            profile=model.create_entity('IfcRectangleHollowProfileDef',ProfileType='AREA',XDim=b,YDim=d,WallThickness=t)
        elif kind=='circle':
            profile=model.create_entity('IfcCircleProfileDef',ProfileType='AREA',Radius=float(p['radius']))
        elif kind=='CHS':
            profile=model.create_entity('IfcCircleHollowProfileDef',ProfileType='AREA',Radius=float(p['radius']),WallThickness=float(p['wall']))
        else: raise ValueError(kind)
        if p['depth']<=0: raise ValueError('Nonpositive extrusion')
        return model.create_entity('IfcExtrudedAreaSolid',SweptArea=profile,Position=position(p),ExtrudedDirection=direction([0,0,1]),Depth=float(p['depth']))

    products={};types={}
    for member in sample['members']:
        cls={'column':'IfcColumn','rafter':'IfcBeam','purlin':'IfcMember','brace':'IfcMember','plate':'IfcPlate','fastener':'IfcMechanicalFastener'}[member['type']]
        product=create_entity(model,ifc_class=cls,name=member['section'])
        product.Tag=member['id'];product.ObjectType=member['role'];product.Description=member['role']
        shapes=[solid(p) for p in member['primitives']]
        shape=shapes[0]
        for other in shapes[1:]: shape=model.create_entity('IfcBooleanResult',Operator='UNION',FirstOperand=shape,SecondOperand=other)
        for cut in member.get('cuts',[]):
            shape=model.create_entity('IfcBooleanResult',Operator='DIFFERENCE',FirstOperand=shape,SecondOperand=solid(cut))
        for clip in member.get('clips',[]):
            shape=model.create_entity('IfcBooleanResult',Operator='INTERSECTION',FirstOperand=shape,SecondOperand=solid(clip))
        rep=model.create_entity('IfcShapeRepresentation',ContextOfItems=body,RepresentationIdentifier='Body',
                                 RepresentationType='CSG' if len(shapes)>1 or member.get('cuts') or member.get('clips') else 'SweptSolid',Items=[shape])
        run('geometry.assign_representation',model,product=product,representation=rep)
        run('geometry.edit_object_placement',model,product=product,matrix=np.eye(4))
        props=dict(MemberId=member['id'],Role=member['role'],SectionName=member['section'],
                   GeometryTemplate=sample.get('detail_rules',{}).get('joint_template','haunched_welded_portal_v1'),StructuralDesignVerified=False)
        if member['type']=='fastener':
            product.PredefinedType='BOLT'
            product.NominalDiameter=member['nominal_diameter_m']
            product.NominalLength=member['nominal_length_m']
        if member['frame_index'] is not None: props['FrameIndex']=member['frame_index']
        edit_pset(model,pset=add_pset(model,product=product,name='Pset_PortalFrameMember'),properties=props)
        key=(cls,member['role'],member['section'])
        if key not in types:
            types[key]=create_entity(model,ifc_class=cls+'Type',name=member['role']+':'+member['section'])
        assign_type(model,related_objects=[product],relating_type=types[key],should_map_representations=False)
        member['ifc_guid']=product.GlobalId
        products[member['id']]=product
    steel=add_material(model,name='Structural Steel',category='Steel')
    assign_material(model,products=list(products.values())+list(types.values()),type='IfcMaterial',material=steel)
    run('spatial.assign_container',model,products=list(products.values()),relating_structure=parent)
    for c in sample['connections']:
        model.create_entity('IfcRelConnectsElements',GlobalId=ifcopenshell.guid.new(),Name=c['kind'],
                            RelatingElement=products[c['a']],RelatedElement=products[c['b']])
    model.write(str(path))
    return model

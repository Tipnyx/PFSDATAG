"""Offline annotation inspector: no server, CDN or fetch required."""
import html
import json
from pathlib import Path

PAGE=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>图纸构件标注检查</title>
<style>body{margin:0;font:15px/1.6 system-ui,sans-serif;background:#edf2f6;color:#193246}header{padding:16px 24px;background:#fff;border-bottom:1px solid #ccd9e2}h1{font-size:23px;margin:0}a{color:#126795}.toolbar{display:flex;gap:14px;align-items:center;flex-wrap:wrap;padding:12px 24px}select,input,button{font:inherit;padding:5px;border:1px solid #b8c8d5;border-radius:4px}main{display:grid;grid-template-columns:minmax(0,1fr) 310px;gap:16px;padding:0 20px 20px}#canvas{background:#fff;border:1px solid #b8c8d5;min-width:0}svg{display:block;width:100%;height:auto}aside{background:#fff;padding:16px;overflow-wrap:anywhere}pre{white-space:pre-wrap;font:13px/1.7 monospace}label{white-space:nowrap}.hint{font-size:13px;color:#506578}#status{padding:0 24px 12px}@media(max-width:900px){main{grid-template-columns:1fr}}</style>
<header><h1>图纸 ↔ 构件 ↔ IFC · __SAMPLE__</h1><a href="../index.html">返回样本目录</a> · <a href="../__MODEL__">打开 IFC</a> · <a href="../samples/__SAMPLE__.json">标注 JSON</a><div class="hint">点击轮廓选择构件；切换视图会保留选择。蓝色虚线为诊断用隐藏边，默认不显示。</div></header>
<div class="toolbar"><select id="view"></select><select id="category"><option value="">全部类别</option></select><input id="search" placeholder="搜索构件 ID / IFC GUID" size="25"><label><input id="edges" type="checkbox" checked>可见轮廓</label><label><input id="boxes" type="checkbox">检测框</label><label><input id="hidden" type="checkbox">隐藏边（诊断）</label><button id="clear">取消选择</button></div>
<div id="status"></div><main><div id="canvas"></div><aside><b>当前构件</b><pre id="details">点击图中轮廓，查看类别、IFC ID 与当前视图状态。</pre><select id="component" style="width:100%"><option value="">按 ID 选择（含不可见构件）</option></select><p class="hint">状态依据三维实体隐线计算。它不等于最终 PNG 的逐像素归属，也不代表可见表面比例。小于阈值的目标保留记录，但不进入检测标签。</p></aside></main>
<script id="payload" type="application/json">__DATA__</script><script>
const data=JSON.parse(document.getElementById('payload').textContent), NS='http://www.w3.org/2000/svg';
const $=id=>document.getElementById(id);let selected=null;
const titles={clean_plan:'无标注投影 · 平面图',clean_front:'无标注投影 · 正立面',clean_side:'无标注投影 · 纵向立面',annotated_plan:'简式标注 · 平面图',annotated_front:'简式标注 · 正立面',annotated_side:'简式标注 · 纵向立面',engineering_plan:'平面图',engineering_front:'正立面',engineering_side:'纵向立面'};
const state={visible:'存在可见边',hidden_only:'只有隐藏边',no_projected_edges:'未输出投影边'};
function option(select,value,label){let o=document.createElement('option');o.value=value;o.textContent=label;select.append(o);}
for(let i=0;i<data.views.length;i++)option($('view'),String(i),titles[data.views[i].name]||data.views[i].name);
const preferred=data.views.findIndex(v=>v.name==='engineering_front');if(preferred>=0)$('view').value=String(preferred);
for(const c of data.categories)option($('category'),String(c.id),c.name_zh+' / '+c.name);
for(const c of data.views[0].components)option($('component'),c.member_id,c.member_id+' · '+c.role);
function node(tag,attrs){let n=document.createElementNS(NS,tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);return n;}
function render(){
 const view=data.views[Number($('view').value)], [w,h]=view.image_size_px;
 const svg=node('svg',{viewBox:`0 0 ${w} ${h}`,width:w,height:h});svg.append(node('image',{href:'../'+view.image_file,width:w,height:h}));
 const category=$('category').value,q=$('search').value.trim().toLowerCase();let shown=0;
 for(const c of view.components){
  const match=(!category||String(c.category_id)===category)&&(!q||(c.member_id+' '+c.ifc_guid).toLowerCase().includes(q));
  if(!match&&selected!==c.member_id)continue;
  const active=selected===c.member_id, color=active?'#ed2846':`hsl(${c.category_id*137.508%360} 75% 36%)`;
  const group=node('g',{'data-member-id':c.member_id,fill:'none',stroke:color,'stroke-width':active?3:1.5,'stroke-linejoin':'round','stroke-linecap':'round',opacity:selected&&!active?.22:.9});
  const title=node('title',{});title.textContent=c.member_id+' | '+c.role+' | '+state[c.visibility];group.append(title);
  function paths(list,hidden=false){for(const p of list){const attrs={points:p.map(x=>x.join(',')).join(' '),'vector-effect':'non-scaling-stroke',style:'cursor:pointer'};if(hidden){attrs.stroke='#2479cf';attrs['stroke-dasharray']='5 4';}group.append(node('polyline',attrs));}}
  if($('edges').checked||active)paths(c.visible_paths_px);
  if($('hidden').checked)paths(c.hidden_paths_px,true);
  if(($('boxes').checked&&c.detection_eligible)||active){const b=c.bbox_visible_xywh;if(b)group.append(node('rect',{x:b[0],y:b[1],width:b[2],height:b[3],'vector-effect':'non-scaling-stroke','stroke-dasharray':'4 3'}));}
  group.addEventListener('click',()=>{selected=c.member_id;$('component').value=selected;render();});svg.append(group);shown++;
 }
 $('canvas').replaceChildren(svg);
 const visible=view.components.filter(c=>c.visibility==='visible').length,eligible=view.components.filter(c=>c.detection_eligible).length;
 $('status').textContent=`${w} × ${h} px · ${view.components.length} 个模型构件 · ${visible} 个有可见边 · ${eligible} 个进入检测标签 · 当前筛选 ${shown} 个`;
 const c=view.components.find(c=>c.member_id===selected);
 $('details').textContent=c?`构件：${c.member_id}\n类别：${c.role}\n截面：${c.section}\nIFC GUID：${c.ifc_guid}\n状态：${state[c.visibility]}\n检测目标：${c.detection_eligible?'是':'否，'+c.ignore_reason}\n可见边长度：${c.visible_edge_length_px.toFixed(2)} px\n框 [x,y,w,h]：${JSON.stringify(c.bbox_visible_xywh)}\n\n跨视图对应使用同一构件 ID。`:'点击图中轮廓，或从下拉列表选择不可见构件。';
}
for(const id of ['view','category','edges','boxes','hidden'])$(id).addEventListener('change',render);
$('search').addEventListener('input',render);$('component').addEventListener('change',()=>{selected=$('component').value||null;render();});
$('clear').addEventListener('click',()=>{selected=null;$('component').value='';render();});render();
</script></html>'''


def write_preview(output,sample):
    from portal_bim.params.export_training_labels import CATEGORIES
    folder=Path(output)/'preview';folder.mkdir(exist_ok=True)
    data=json.dumps(dict(views=sample['views'],categories=CATEGORIES),ensure_ascii=False,separators=(',',':')).replace('<',chr(92)+'u003c')
    page=PAGE.replace('__SAMPLE__',html.escape(sample['sample_key'])).replace('__MODEL__',sample['model_file']).replace('__DATA__',data)
    (folder/(sample['sample_key']+'.html')).write_text(page,encoding='utf-8')


def write_index(output,samples):
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>构件标注数据集</title><style>body{font:16px/1.7 system-ui,sans-serif;max-width:1100px;margin:36px auto;padding:0 24px;background:#f0f4f7;color:#193246}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:20px}article{background:white;padding:20px;border-radius:10px}img{width:100%}a{color:#17698c}</style><h1>图纸—构件—IFC 对应标注</h1><p>点击样本进入叠加检查：切换三视图与带标注图纸、筛选构件类别、查看检测框、点击构件追溯 IFC ID。</p><p><a href="coco_instances.json">COCO 检测标注</a> · <a href="categories.json">固定类别表</a> · <a href="label_audit.json">标注审计</a> · <a href="TRAINING_LABELS.md">格式与用法</a></p><p>检测框基于可见投影边线，隐藏构件保留在详细 JSON 中。标注轮廓是折线，不是闭合分割掩码。同一建筑的所有视图必须放入同一训练或测试分组。</p><div class="grid">']
    for sample in samples:
        sid=sample['sample_key'];view=next((v for v in sample['views'] if v['name']=='engineering_front'),sample['views'][0])
        parts.append(f'<article><h2><a href="preview/{sid}.html">{sid} · 打开交互检查</a></h2><a href="preview/{sid}.html"><img loading="lazy" src="{view["image_file"]}" alt="结构图预览"></a><p>{len(sample["views"])} 张图 · {len(view["components"])} 个构件</p></article>')
    parts.append('</div></html>');(Path(output)/'index.html').write_text('\n'.join(parts),encoding='utf-8')

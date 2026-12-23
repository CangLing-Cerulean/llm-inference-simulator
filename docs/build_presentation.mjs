import fs from "node:fs/promises";
import nodeProcess from "node:process";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const [moduleDir, skillDir, pythonExecutable] = nodeProcess.argv.slice(2);
nodeProcess.env.RUNTIME_NODE_MODULES = moduleDir;
const { Presentation, PresentationFile } = await import(
  pathToFileURL(path.join(moduleDir, "@oai/artifact-tool/dist/artifact_tool.mjs")).href
);
const { applyPresentationChartFont, finalizePresentation, makeSpeakerNotesParagraphs } = await import(
  pathToFileURL(path.join(skillDir, "container_tools/artifact_tool_utils.mjs")).href
);
const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const stage = path.join(root, "build/ppt-v4");
await fs.mkdir(stage, { recursive: true });
const d = JSON.parse(await fs.readFile(path.join(root, "results/final/overview.json"), "utf8"));
const deck = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const font = "Microsoft YaHei";
const navy = "#102840", teal = "#008470", muted = "#475E71", gray = "#8194A6";
const paper = "#FFFFFF", highlight = "#DBF3EC", gold = "#A66623", blue = "#2A6DA6";
const L = 76;
const pct = (n, k=1) => (Number(n)*100).toFixed(k)+"%";
const fmt = (value, digits=0) => Number(value).toLocaleString("en-US",
  { minimumFractionDigits: digits, maximumFractionDigits: digits });
const label = {fcfs:"FCFS", static:"静态批处理", continuous:"连续批处理"};
const subtitle = (s, copy) => tx(s, copy, L, 116, 1128, 44, {fontSize:"19pt", color:muted}, "Subtitle");

function tx(s, copy, x, y, width, height, style={}, name="Text") {
  const shape = s.shapes.add({name, geometry:"textbox", position:{left:x,top:y,width,height},
    fill:"none", line:{fill:"none",width:0}});
  shape.text = copy;
  shape.text.style = {fontSize:"18pt", typeface:font, color:navy, insets:0, wrap:"none",
    verticalAlignment:"middle", ...style};
  return shape;
}
function rect(s, x, y, width, height, fill, name="Shape") {
  if (width <= 0) return;
  s.shapes.add({name, geometry:"rect", position:{left:x,top:y,width,height},
    fill, line:{fill:"none",width:0}});
}
function page(title) {
  const slide = deck.slides.add();
  slide.background.fill = paper;
  tx(slide,title,L,52,1128,66,{fontSize:"34pt",bold:true},"Title");
  return slide;
}
function notes(s,cues,sources) {
  s.speakerNotes.text = makeSpeakerNotesParagraphs({cues,sources});
}
function footer(s,copy) {
  tx(s,copy,L,661,1128,26,{fontSize:"11pt",color:muted},"Source");
}
function table(s, rows, x, y, widths, rowHeight=55, marked=-1) {
  const width = widths.reduce((a,b)=>a+b,0);
  const t = s.tables.add({rows:rows.length,columns:widths.length,values:rows,left:x,
    top:y,width,height:rows.length*rowHeight,columnWidths:widths});
  t.styleOptions = {headerRow:false,firstColumn:false,bandedRows:false};
  rows.forEach((_,i)=>{
    t.rows[i].height=rowHeight;
    widths.forEach((_,j)=>{
      const c=t.getCell(i,j);
      c.fill=i===0?navy:i===marked?highlight:i%2?"#EFF4F6":paper;
      c.text.style={typeface:font,fontSize:"17pt",bold:i===0||i===marked,
        alignment:j===0?"left":"right",verticalAlignment:"middle",color:i===0?paper:navy};
    });
  });
  t.borders.assign({style:"solid",fill:"#DCE5EB",width:1});
}

const cover=deck.slides.add();
cover.background.fill=navy;
tx(cover,"课程大作业  题目二",L,100,1128,42,{color:"#9BE1CC",fontSize:"17pt",bold:true});
tx(cover,"大模型推理引擎仿真",L,218,1128,112,{color:paper,fontSize:"57pt",bold:true},"Title");
tx(cover,"C++ 如何独立替换调度策略和执行后端",L,359,1128,62,
  {color:"#D3E2EC",fontSize:"28pt"},"Subtitle");
notes(cover,["用户同时提交长短不一的请求时，调度器需要在有限 KV 空间内决定何时补位。",
  "先用三条请求讲清执行过程，再解释对象的分工，最后看仿真和真机结果。"],
  ["课程题目二要求。"]);

const process=page("一条请求结束，下一轮就能补位");
subtitle(process,"Prefill 处理输入并产生首 token，Decode 此后逐 token 生成。");
const step = d.demo_steps.filter(r=>r.policy==="continuous");
const req = d.demo_requests.filter(r=>r.policy==="continuous");
const x = t => 213 + (t / 3236) * 945;
const y = id => 240 + (Number(id)-1)*83;
for (const r of req) {
  tx(process,"请求 "+r.id,L,y(r.id)-4,120,41,{fontSize:"18pt",bold:true});
  rect(process,x(r.arrival_us),y(r.id),x(r.admitted_us)-x(r.arrival_us),34,"#CAD5DE","排队");
}
for (const r of step) {
  const mid=Number(r.start_us)+Number(r.decode_us);
  for (const [ids,a,b,c,name] of [[r.decode_ids,r.start_us,mid,blue,"Decode"],[r.prefill_ids,mid,r.end_us,teal,"Prefill"]]) {
    if (ids) for (const id of ids.split("|")) rect(process,x(a),y(id),x(b)-x(a)-2,34,c,name);
  }
}
rect(process,x(1204),202,2,240,gold,"补位标记");
for (const time of [0,274,1204,2306,3236]) {
  tx(process,fmt(time)+(time===3236?" μs":""),x(time)-58,454,116,36,
    {fontSize:"14pt",alignment:"center",color:muted});
}
for (const [i, name, color] of [[0,"等待","#CAD5DE"],[1,"Prefill",teal],[2,"Decode",blue]]) {
  rect(process,L+i*170,520,18,17,color);
  tx(process,name,L+26+i*170,511,120,36,{fontSize:"16pt",color:muted});
}
tx(process,"第 1204 μs，请求 2 结束，请求 3 入批，请求 1 继续 Decode。",L,564,1128,50,
  {fontSize:"21pt",bold:true,color:teal});
footer(process,"三请求手算用例，批上限 2，KV 容量 11，每轮 10 token");
notes(process,["演示运行 .\\bin\\llm_sim.exe --scenario demo --batch 2 --kv 11 --step-tokens 10 --trace。",
  "同样三个请求，FCFS 用时 4986 μs，静态批处理用时 3986 μs，连续批处理 3236 μs。"],["三请求逐轮导出，results/final/simulation/demo_hand/steps.csv。"]);

const design=page("同一个引擎可以替换调度策略和执行后端");
subtitle(design,"Engine 通过基类引用调用虚函数。更换策略时，请求状态和缓存检查仍由原对象负责");
table(design,[["接口","引擎提出的问题","运行时可选实现"],
  ["BatchingPolicy","何时可以补位？","FCFS、静态批处理、连续批处理"],
  ["AdmissionPolicy","哪些请求先入批？","FIFO、Backfill、短请求优先、QUBO"],
  ["ExecutionBackend","如何执行这批请求？","公式仿真、校准仿真、真实 Qwen"]],
  L,190,[277,336,515],62,2);
tx(design,"engine.run(batching, fifo)       engine.run(batching, backfill)",L,461,1128,63,
  {fontSize:"23pt",bold:true,color:teal});
tx(design,"Backfill 可跳过暂时放不下的队首请求。队首等待满 80 ms 后，后续请求停止绕行。",L,545,1128,56,
  {fontSize:"18pt",color:muted});
footer(design,"RequestState 保护生成进度，KVCacheManager 检查每条请求的预留和实际用量。");
notes(design,["两次 run 复用同一批输入，运行状态各自独立。策略只返回请求编号，无法直接改动请求或缓存。",
  "FCFS 限制一个槽位并强制 FIFO。动态补位与选择谁进入批次是两个独立问题。"],
  ["include/llm_sim/scheduler.hpp、request.hpp、kv_cache.hpp 和 src/engine.cpp。","Mu-yin/llm-inference-simulator，abe90ca。"]);

const performance=page("混合负载的吞吐达到静态批处理的 2.42 倍");
subtitle(performance,"相同请求、KV 容量和预设耗时。轻载时三种策略吞吐相同。");
tx(performance,"生成吞吐量（token/s）",L,174,650,40,{fontSize:"19pt",bold:true},"Panel heading");
const c=performance.charts.add("bar",{
  title:"", position:{left:L,top:220,width:700,height:372},
  categories:["轻载","突发","混合"],
  series:["fcfs","static","continuous"].map((p,i)=>({name:label[p],fill:[gray,blue,teal][i],
    values:["light","burst","mixed"].map(load=>Number(d.baseline.find(r=>r.scenario===load&&r.policy===p).throughput_tok_s))})),
  barOptions:{direction:"column",grouping:"clustered",gapWidth:90,overlap:0},
  hasLegend:true,legend:{position:"bottom",overlay:false,textStyle:{fontSize:16,fill:muted}},
  xAxis:{textStyle:{fontSize:16,fill:muted}},
  yAxis:{min:0,max:6500,majorUnit:2000,textStyle:{fontSize:14,fill:muted},
    majorGridlines:{fill:"#DFE7ED",width:1,style:"solid"}},
  chartFill:paper,plotAreaFill:paper,
});
applyPresentationChartFont(c,{fontFamily:font});
const mixed=d.baseline.filter(r=>r.scenario==="mixed");
tx(performance,"静态与连续批处理对比",805,219,390,46,{fontSize:"19pt",bold:true},"Panel heading");
tx(performance,"平均 TTFT",805,293,380,38,{fontSize:"18pt",color:muted});
tx(performance,fmt(mixed[1].mean_ttft_ms)+" 降至 "+fmt(mixed[2].mean_ttft_ms)+" ms",805,332,390,48,{fontSize:"26pt",bold:true,color:teal});
tx(performance,"平均 TPOT",805,420,380,38,{fontSize:"18pt",color:muted});
tx(performance,fmt(mixed[1].mean_tpot_ms,2)+" 升至 "+fmt(mixed[2].mean_tpot_ms,2)+" ms",805,459,390,48,{fontSize:"26pt",bold:true});
footer(performance,"每组 120 条请求，种子 42。TTFT 表示首 token 时延，TPOT 表示首 token 之后的平均生成间隔。");
notes(performance,["动态补位提高设备利用率，缩短排队时间。单轮处理更多请求和插入 Prefill 会拉长请求内的生成间隔。",
  "相对固定分块 128，自适应联动使 P99 间隔降低 12.0%，代价是吞吐下降 10.1%，P95 首 token 时延增加 27.1%。"],["三种模拟策略汇总，results/final/simulation/baseline/summary.csv 和 adaptive-overview.csv。"]);

const real=page("Qwen 实测中，补位减少平均等待，长请求等得更久");
subtitle(real,"RTX 5060 Laptop 运行 Qwen2.5-0.5B，逻辑 KV 上限为 77 个槽位");
const lines=(await fs.readFile(path.join(root,"results/final/fusion/native_summary.csv"),"utf8")).trim().split(/\r?\n/);
if (lines.length !== 6) throw new Error("Expected five native policies");
const orders={fcfs:"FCFS", static:"静态批处理", fifo:"连续批处理 FIFO", backfill:"连续批处理 Backfill", "predicted-short":"预测短请求优先"};
table(real,[["入批方式","吞吐（token/s）","平均首 token（ms）","长请求首 token（ms）"],
  ...lines.slice(1).map(line=>{const [p,,rate,mean,long]=line.split(",");return [orders[p],fmt(rate,1),fmt(mean,1),fmt(long,1)]})],
  L,180,[282,231,287,328],53,4);
tx(real,"Backfill 让第 3 条请求提前入批，第 2 条长请求推迟到后续批次。",L,528,1128,55,{fontSize:"22pt",bold:true,color:teal});
tx(real,"5 条请求共生成 64 个 token。每种策略预热 2 次后交错测量 5 次，表中取中位数。",L,588,1128,40,{fontSize:"17pt",color:muted});
footer(real,"墙钟计时包含调度和采样。第 2 条生成 32 个 token，其他请求各生成 8 个。");
notes(real,["收紧的是引擎的逻辑预算，模型仍使用 8192 槽位的物理上下文。相同输入下，FIFO 会等待队首能放入。",
  "平均首 token 等待下降 62.6%，长请求却多等约 76 ms。此处只代表这组小规模负载。",
  "另在 30 组混合仿真中，预测短请求优先有 26 组降低平均总时延，配对变化中位数为 −2.14%。"],
  ["results/final/fusion/fusion.csv、native_summary.csv、summary.csv。"]);

for (const [i,s] of deck.slides.items.entries()) {
  const png=await deck.export({slide:s,format:"png",scale:1});
  await fs.writeFile(path.join(stage,"slide-"+(i+1)+".png"),new Uint8Array(await png.arrayBuffer()));
}
const candidatePath=path.join(stage,"draft.pptx");
await (await PresentationFile.exportPptx(deck)).save(candidatePath);
const validatedDirectory=await fs.mkdtemp(path.join(stage,"validated-"));
const finalPath=path.join(validatedDirectory,"汇报.pptx");
await finalizePresentation({
  workspaceDir:root, candidatePath, finalPath,
  maxTotalSlideCount:5, pythonExecutable,
  integrityValidatorPath:path.join(skillDir,"container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath:path.join(skillDir,"container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs:["--expected-slide-size-emu","12192000,6858000",
    "--require-native-table-slide","3","--require-native-table-slide","5"],
  chartSources:{"ppt/slides/charts/chart1.xml":"三种模拟策略汇总，results/final/simulation/baseline/summary.csv"},
  requiredNativeTableOwnerSlides:[3,5],requiredNativeChartOwnerSlides:[4],
  materializeLiteralChartWorkbooks:true,fontPolicy:{basis:"design",families:[font]},
  verifyArtifactToolImport:true,receiptPath:path.join(stage,path.basename(validatedDirectory)+"-validation.json")
});
await fs.mkdir(path.join(root,"submission"),{recursive:true});
await fs.copyFile(finalPath,path.join(root,"submission/汇报_v4.pptx"));

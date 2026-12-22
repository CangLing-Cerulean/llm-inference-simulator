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
const stage = path.join(root, "build/ppt-v3");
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
tx(cover,"连续批处理、KV 管理与 Qwen 真机验证",L,359,1128,62,
  {color:"#D3E2EC",fontSize:"28pt"},"Subtitle");
notes(cover,["用户同时提交长短不一的请求时，调度器需要在有限 KV 空间内决定何时补位。",
  "先用三条请求讲清执行过程，再给出批处理、缓存策略和真机的测量结果。"],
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

const cache=page("预测输出长度可以减少闲置的 KV");
subtitle(cache,"混合负载，容量 2048 槽位，分块 128，10 个独立验证种子。");
const kvName={oracle:"已知实际长度",maximum:"最大长度预留",dynamic:"按需增长",predicted:"P90 预测预留"};
table(cache,[["KV 策略","吞吐（token/s）","平均闲置槽位","暂停次数"],
  ...d.kv.map(r=>[kvName[r.strategy],fmt(r.throughput_tok_s),fmt(r.mean_idle_reservation,1),fmt(r.pauses,1)])],
  L,189,[300,293,293,242],55,4);
const forecast=d.kv.find(r=>r.strategy==="predicted");
tx(cache,"预测预留比最大长度预留少占用 "+pct(-forecast.mean_idle_reservation_change)+" 的闲置槽位。",L,481,1128,52,
  {fontSize:"23pt",bold:true,color:teal});
tx(cache,"按需增长节省更多预留槽位，容量不足时需要暂停和重算。",L,551,1128,40,{fontSize:"18pt",color:muted});
footer(cache,"表为各项中位数。百分比为按种子配对变化的中位数。");
notes(cache,["预测用最近 128 条完成请求的 P90，冷启动先按 32 token 估计。输入加预估输出决定接纳预留。",
  "QUBO 扩展把容量约束写成二次惩罚。40 组小例中 33 组命中精确最优。计入开销后平均总时延未稳定改善。"],
  ["KV 结果汇总、QUBO 求解质量和计时对照，results/final。"]);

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
tx(performance,"混合负载（静态 → 连续）",805,219,390,46,{fontSize:"19pt",bold:true},"Panel heading");
tx(performance,"平均 TTFT",805,293,380,38,{fontSize:"18pt",color:muted});
tx(performance,fmt(mixed[1].mean_ttft_ms)+" 降至 "+fmt(mixed[2].mean_ttft_ms)+" ms",805,332,390,48,{fontSize:"26pt",bold:true,color:teal});
tx(performance,"平均 TPOT",805,420,380,38,{fontSize:"18pt",color:muted});
tx(performance,fmt(mixed[1].mean_tpot_ms,2)+" 升至 "+fmt(mixed[2].mean_tpot_ms,2)+" ms",805,459,390,48,{fontSize:"26pt",bold:true});
footer(performance,"每组 120 条请求，种子 42。TTFT 从请求到达时开始计时。");
notes(performance,["动态补位提高设备利用率，缩短排队时间。单轮处理更多请求和插入 Prefill 会拉长请求内的生成间隔。",
  "相对固定分块 128，自适应联动使 P99 间隔降低 12.0%，代价是吞吐下降 10.1%，P95 首 token 时延增加 27.1%。"],["三种模拟策略汇总，results/final/simulation/baseline/summary.csv 和 adaptive-overview.csv。"]);

const real=page("同一套 C++ 调度器驱动真实 Qwen");
subtitle(real,"RTX 5060 Laptop，Qwen2.5-0.5B-Instruct Q4_K_M，Vulkan。");
const fixed=d.native.filter(r=>r.mode==="fixed");
table(real,[["固定输出策略","真机吞吐（token/s）","平均首 token（ms）"],
  ...fixed.map(r=>[label[r.policy],fmt(r.throughput_wall,1),fmt(r.mean_wall_ttft_ms,1)])],
  L,190,[342,397,389],58,2);
tx(real,"留出配置的阶段耗时平均相对误差",L,391,1110,47,{fontSize:"21pt",bold:true},"Panel heading");
const cal = Object.fromEntries(d.calibration.map(r=>[r.phase,r]));
tx(real,"Prefill  "+pct(cal.prefill.calibrated_mape),L,451,505,71,{fontSize:"34pt",bold:true,color:teal});
tx(real,"Decode  "+pct(cal.decode.calibrated_mape),645,451,559,71,{fontSize:"34pt",bold:true,color:teal});
tx(real,"30 对输出中 24 对完全一致。重放发现，组批会改变得分接近的候选顺序。",L,552,1128,40,{fontSize:"17pt",color:muted});
footer(real,"真机每组 5 条请求、固定生成 64 个 token，按墙钟取 3 次中位数。校准每阶段留出 18 组配置。");
notes(real,["直接用 llama.cpp C 接口执行每轮任务和采样。真机日志记录补位、逐 token 输出和 KV 清理。",
  "固定输出组的分歧在结束标记之后。自然停止组第 2 条的第 27 个 token 出现分歧，前两名得分只差约 0.00093。拆开任一阶段的组批后恢复为 FCFS 的首选。"],
  ["真机固定输出对照和校准留出验证，results/final/native 与 results/final/calibration。"]);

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
await fs.copyFile(finalPath,path.join(root,"submission/汇报_v3.pptx"));

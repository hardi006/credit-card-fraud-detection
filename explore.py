"""Rebuild the offline validation explorer from aggregate model outputs."""
import csv
import json
from pathlib import Path

out = Path("outputs")
with (out / "validation_queue.csv").open(encoding="utf-8") as f:
    options = list(csv.DictReader(f))
with (out / "split_audit.csv").open(encoding="utf-8") as f:
    valid = next(row for row in csv.DictReader(f) if row["split"] == "Validation")
settings = json.loads((out / "selection.json").read_text(encoding="utf-8"))
points = [[int(r["alerts"]), int(r["tp"]), float(r["threshold"])] for r in options]
chosen = next(i for i, r in enumerate(options) if r["selected"] == "True")
params = dict(points=points, selected=chosen, model=settings["model"], n=int(valid["rows"]),
              positives=int(valid["fraud"]))
html = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fraud detection | Review capacity</title>
<style>
:root{--ink:#162f41;--t:#006e64;--p:#e2f2ed;--gray:#486073;--line:#c9d7dc;--red:#ad4325}
*{box-sizing:border-box}body{background:#f6f7f4;color:var(--ink);font:16px/1.45 system-ui,sans-serif;margin:0}
main{max-width:980px;padding:2.9rem 2.5rem;margin:auto}
header{display:flex;align-items:center;gap:15px;border-bottom:1px solid var(--ink);padding-bottom:16px}
.tag,header,dt{font:600 12px/1.4 ui-monospace,monospace;text-transform:uppercase;letter-spacing:.07em}
header,.tag{color:var(--t)}header span:last-child{margin-left:auto;text-align:right;color:var(--gray)}
h1{font:normal clamp(33px,4.5vw,50px)/1.15 Georgia,serif;letter-spacing:-.035em;margin:26px 0 10px}
p{margin:5px 0 22px;color:var(--gray)}h2{font-size:17px;margin:0 0 6px}
section{padding:26px 30px;background:white;border:1px solid var(--line);border-radius:8px}
.controls,.numbers{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
output{font-size:32px;line-height:1.15;font-weight:650;letter-spacing:-.03em;display:block;font-variant-numeric:tabular-nums}
button{font:600 13px/1.45 system-ui;color:var(--t);background:#fff;border:1px solid var(--line);padding:8px 12px;border-radius:5px;cursor:pointer}
button[aria-pressed=true]{color:white;background:var(--t);border-color:var(--t)}button:hover{border-color:var(--t)}
button:focus-visible,input:focus-visible{outline:3px solid #3c71b3;outline-offset:3px}
.buttons{display:flex;flex-wrap:wrap;gap:7px}
input{margin:16px 0 0;width:100%;cursor:pointer;accent-color:var(--t);height:22px}
.numbers{color:var(--gray);font-size:13px;font-variant-numeric:tabular-nums}
dl{display:grid;grid-template-columns:repeat(3,1fr);border-block:1px solid var(--line);padding:18px 0;margin:22px 0}
dt{color:var(--gray)}dd{margin:4px 0 0;font-size:28px;font-weight:650;line-height:1.1;font-variant-numeric:tabular-nums}
.row{display:grid;grid-template-columns:1fr 1fr;gap:40px}
.bar{height:13px;background:#e1e8ec;display:flex;border-radius:3px;overflow:hidden;margin:13px 0}
.bar b{display:block;background:var(--t)}.bar.cases{background:#d6e0e6}.bar.alerts{background:#e79372}
strong{font-weight:650}small{font-size:13px}.count{display:flex;justify-content:space-between;flex-wrap:wrap;gap:4px;color:var(--gray);font-size:14px}
.count strong{color:var(--t)}.alerts+.count span{color:var(--red)}
#story{margin:24px 0 0;border-left:3px solid var(--t);background:var(--p);padding:14px 17px;line-height:1.55;font-size:15px;color:var(--ink)}
footer{font-size:13px;color:var(--gray);margin:18px 0;line-height:1.65}
@media(max-width:700px){main{padding:22px 14px}header{font-size:10px}section{padding:18px 15px}.row{grid-template-columns:1fr;gap:20px}
dt{font-size:10px;letter-spacing:0}dd{font-size:23px}button{font-size:12px;padding:7px}h1{font-size:35px}.numbers{font-size:12px}}
</style></head><body><main>
<header><span>Fraud analytics &nbsp; / &nbsp; Validation</span><span id="model"></span></header>
<h1>How many alerts should we review?</h1>
<p id="intro"></p>
<section aria-label="Review queue simulator">
<div class="controls">
<label for="queue"><span class="tag">Review queue</span><output id="volume" for="queue"></output></label>
<div class="buttons"><button id="best">Best F1</button><button id="more">120 reviews</button>
<button id="default">0.50 cutoff</button></div>
</div>
<input type="range" min="1" max="200" step="1" id="queue" aria-label="Review capacity, 1 to 200 transactions">
<div class="numbers"><span>1</span><span id="threshold"></span><span>200</span></div>
<dl><div><dt>Precision</dt><dd id="p"></dd></div><div><dt>Recall</dt><dd id="r"></dd></div><div><dt>F1-score</dt><dd id="f"></dd></div></dl>
<div class="row">
<div><h2>What enters the queue?</h2>
<div class="bar alerts"><b id="pr"></b></div>
<div class="count"><strong id="true"></strong><span id="false"></span></div></div>
<div><h2>How much fraud is caught?</h2>
<div class="bar cases"><b id="rr"></b></div>
<div class="count"><strong id="caught"></strong><span id="missed"></span></div></div>
</div><div role="status" id="story"></div></section>
<footer>Use the slider to set a review limit. The queue includes all transactions tied at the cutoff, so some limits leave a slot unused. The displayed cutoff is rounded. Risk scores are not calibrated probabilities. Only validation observations are used here. The test results in the report stay fixed.</footer>
</main><script>
const data=__DATA__;
const get=id=>document.getElementById(id), put=(id,value)=>get(id).textContent=value;
const pct=f=>(100*f).toFixed(1)+'%', slider=get('queue'), points=data.points;
const base=points[data.selected], ref=points.filter(row=>row[2]>=.5).at(-1);
put('model',data.model);
put('intro','Explore '+data.n.toLocaleString('en-US')+' transactions and '+data.positives+' confirmed frauds from hours 24 to 36. Lowering the score cutoff sends more transactions to review.');
function change(amount,original=false){
  slider.value=amount;
  const [a,t,score]=points.filter(row=>row[0]<=+slider.value).at(-1);
  const fp=a-t, missed=data.positives-t;
  put('volume',a+' alert'+(a===1?'':'s'));
  slider.setAttribute('aria-valuetext',slider.value+' review slots, '+a+' alerts');
  put('threshold','Limit '+slider.value+'   ·   Cutoff '+(original?.5:score).toFixed(5));
  put('p',pct(t/a));put('r',pct(t/data.positives));put('f',(2*t/(a+data.positives)).toFixed(3));
  put('true',t+' confirmed');put('false',fp+' false alert'+(fp===1?'':'s'));
  put('caught',t+' of '+data.positives+' detected');put('missed',missed+' missed');
  get('pr').style.width=pct(t/a);get('rr').style.width=pct(t/data.positives);
  const delta=(n,unit)=>n===0?'the same number of '+unit+'s':Math.abs(n)+(n>0?' more ':' fewer ')+unit+(Math.abs(n)===1?'':'s');
  put('story',a===base[0]?'The highest validation F1 occurs at '+a+' alerts. Reviewers would find '+t+' frauds, investigate '+fp+' false alerts and miss '+missed+' frauds.':
    'Compared with the '+base[0]+'-alert F1 choice, this queue has '+delta(t-base[1],'detected fraud')+' and '+delta(fp-(base[0]-base[1]),'false alert')+'.');
  for (const [btn,active] of [['best',a===base[0]],['more',a===120],['default',original]])get(btn).setAttribute('aria-pressed',active?'true':'false');
}
slider.oninput=()=>change(slider.value);
get('best').onclick=()=>change(base[0]);
get('more').onclick=()=>change(120);
get('default').onclick=()=>change(ref[0],true);
change(base[0]);
</script></body></html>"""
(out / "Review_Queue.html").write_text(
    html.replace("__DATA__", json.dumps(params, separators=(",", ":"))), encoding="utf-8")
